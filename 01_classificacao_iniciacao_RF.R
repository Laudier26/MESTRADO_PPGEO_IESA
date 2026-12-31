# ==========================================================
# RANDOM FOREST - SUSCETIBILIDADE À EROSÃO LINEAR (CERRADO)
# Treino 70% | Teste 30% | Validação cruzada k=10
# Motor: Ranger (Processamento em Paralelo)
# AUTOR: Laudier L. Abreu (Otimizado)
# ==========================================================

# ==========================================================
# 1. PACOTES E CONFIGURAÇÕES INICIAIS
# ==========================================================
library(sf)
library(terra)
library(dplyr)
library(tidymodels)
library(ranger)
library(pROC)
library(vip)
library(ggplot2)

# Definir diretórios principais
dir_base       <- "G:/Mestrado_UFG"
dir_rasters    <- file.path(dir_base, "VARIAVEIS/PADRONIZADOS")
dir_resultados <- file.path(dir_base, "RESULTADOS")
if (!dir.exists(dir_resultados)) dir.create(dir_resultados, recursive = TRUE)

colunas_categoricas <- c("USO_COBERTURA", "PEDOLOGIA_IBGE", "LITOLOGIA_IBGE")

# ==========================================================
# 2. CARREGAR DADOS E EXTRAIR VARIÁVEIS RASTERS
# ==========================================================
amostras <- st_read(file.path(dir_base, "amostras_treinamento.shp"), quiet = TRUE)

lista_rasters   <- list.files(dir_rasters, pattern = "\\.tif$", full.names = TRUE)
stack_variaveis <- rast(lista_rasters)
nomes_preditoras <- names(stack_variaveis)

# Extração dos valores para os pontos
valores_extraidos <- terra::extract(stack_variaveis, vect(amostras), ID = FALSE)

# Mantém a idade real em anos e preenche apenas os NAs (não-pastagem) com 0
valores_extraidos <- valores_extraidos %>%
  mutate(idade_pastagem_2018 = ifelse(is.na(idade_pastagem_2018), 0, idade_pastagem_2018))

# ==========================================================
# 3. PREPARAR TABELA PARA MODELAGEM
# ==========================================================
# Mantém APENAS a variável resposta ('classe') e as preditoras dos rasters
dados <- amostras %>%
  st_drop_geometry() %>%
  select(classe) %>%
  bind_cols(valores_extraidos) %>%
  na.omit() %>%
  mutate(
    across(all_of(intersect(colunas_categoricas, names(.))), as.factor),
    classe = factor(classe, levels = c(0, 1), labels = c("ausencia", "presenca"))
  )

# Conferir balanceamento e estrutura
print(table(dados$classe))

# ==========================================================
# 4. SEPARAÇÃO TREINO (70%) E TESTE (30%) E CV (k = 10)
# ==========================================================
set.seed(123)
divisao <- initial_split(dados, prop = 0.7, strata = classe)
treino  <- training(divisao)
teste   <- testing(divisao)

set.seed(123)
folds <- vfold_cv(treino, v = 10, strata = classe)

# ==========================================================
# 5. PRÉ-PROCESSAMENTO (RECIPE) E MODELO (RANGER)
# ==========================================================
rec <- recipe(classe ~ ., data = treino) %>%
  step_zv(all_predictors()) %>%
  step_unknown(all_nominal_predictors()) %>%
  step_novel(all_nominal_predictors()) %>%
  step_dummy(all_nominal_predictors())

num_cores <- max(1, parallel::detectCores() - 1)

rf_modelo <- rand_forest(
  trees = 500,
  mtry  = tune(),
  min_n = tune()
) %>%
  set_engine(
    "ranger",
    importance  = "permutation",
    num.threads = num_cores
  ) %>%
  set_mode("classification")

workflow_rf <- workflow() %>%
  add_recipe(rec) %>%
  add_model(rf_modelo)

# ==========================================================
# 6. AJUSTE DOS PARÂMETROS (TUNE GRID)
# ==========================================================
# Limita o máximo de mtry ao número total de colunas preditoras
max_mtry <- ncol(treino) - 1

parametros <- grid_regular(
  mtry(range = c(5, max_mtry)),
  min_n(range = c(2, 20)),
  levels = 5
)

set.seed(123)
ajuste <- tune_grid(
  workflow_rf,
  resamples = folds,
  grid      = parametros,
  metrics   = metric_set(roc_auc, accuracy, sens, spec)
)

saveRDS(ajuste, file.path(dir_resultados, "ajuste_cv.rds"))

# ==========================================================
# 7. FINALIZAR E TREINAR O MODELO FINAL
# ==========================================================
melhor <- select_best(ajuste, metric = "roc_auc")
print(melhor)

modelo_final_treinado <- workflow_rf %>%
  finalize_workflow(melhor) %>%
  fit(data = treino)

saveRDS(modelo_final_treinado, file.path(dir_resultados, "modelo_final_treinado.rds"))

# ==========================================================
# 8. AVALIAÇÃO NO CONJUNTO DE TESTE (ROC E MÉTRICAS)
# ==========================================================
pred_prob   <- predict(modelo_final_treinado, new_data = teste, type = "prob")
pred_classe <- predict(modelo_final_treinado, new_data = teste, type = "class")

resultado_teste <- teste %>%
  select(classe) %>%
  bind_cols(pred_prob, pred_classe)

# Curva ROC e AUC
roc_obj <- roc(
  response  = resultado_teste$classe,
  predictor = resultado_teste$.pred_presenca,
  levels    = c("ausencia", "presenca"),
  quiet     = TRUE
)

auc_valor <- as.numeric(auc(roc_obj))
ic_auc    <- ci.auc(roc_obj)

# Matriz de Confusão e Métricas
cm <- conf_mat(resultado_teste, truth = classe, estimate = .pred_class)
metricas_cm <- summary(cm)

accuracy      <- metricas_cm %>% filter(.metric == "accuracy") %>% pull(.estimate)
sensibilidade <- metricas_cm %>% filter(.metric == "sens")     %>% pull(.estimate)
especificidade <- metricas_cm %>% filter(.metric == "spec")    %>% pull(.estimate)

tabela_metricas <- tibble(
  Metrica = c("AUC", "IC95_Inferior", "IC95_Superior", "Accuracy", "Sensibilidade", "Especificidade"),
  Valor   = c(auc_valor, ic_auc[1], ic_auc[3], accuracy, sensibilidade, especificidade)
)

print(tabela_metricas)
write.csv(tabela_metricas, file.path(dir_resultados, "metricas_teste.csv"), row.names = FALSE)

# Plot Curva ROC
png(file.path(dir_resultados, "curva_roc.png"), width = 1800, height = 1500, res = 300)
plot(
  roc_obj,
  legacy.axes = TRUE,
  col  = "#1f78b4",
  lwd  = 3,
  main = "Curva ROC - Random Forest"
)
legend(
  "bottomright",
  bty    = "o",
  bg     = "white",
  cex    = 0.9,
  legend = c(
    sprintf("AUC = %.3f", auc_valor),
    sprintf("IC95%% = %.3f - %.3f", ic_auc[1], ic_auc[3]),
    sprintf("Accuracy = %.3f", accuracy),
    sprintf("Sensibilidade = %.3f", sensibilidade),
    sprintf("Especificidade = %.3f", especificidade)
  )
)
dev.off()

# ==========================================================
# 9. IMPORTÂNCIA DAS VARIÁVEIS (VIP)
# ==========================================================
modelo_rf_fit <- extract_fit_parsnip(modelo_final_treinado)$fit

p_vip_col <- vip(modelo_rf_fit, num_features = 20, geom = "col", fill = "darkred") +
  theme_minimal() +
  labs(title = "Importância das Variáveis - Suscetibilidade à Erosão Linear")

p_vip_pt <- vip(modelo_rf_fit, num_features = 20, geom = "point", horizontal = TRUE) +
  theme_minimal(base_size = 14)

print(p_vip_col)
ggsave(file.path(dir_resultados, "importancia_variaveis.png"), p_vip_col, width = 8, height = 6, dpi = 300)

# ==========================================================
# 10. PREPARO DO STACK E PREDIÇÃO ESPACIAL (MAPA FINAL)
# ==========================================================
# Mantém a idade real em anos e substitui apenas os NAs por 0
camada_pastagem <- terra::ifel(
  is.na(stack_variaveis[["idade_pastagem_2018"]]), 
  0, 
  stack_variaveis[["idade_pastagem_2018"]]
)

# Aplica a máscara da área de estudo para que o 0 não preencha fora do limite
stack_variaveis[["idade_pastagem_2018"]] <- terra::mask(
  camada_pastagem, 
  stack_variaveis[["USO_COBERTURA"]]
)

# 10.2 Converter categóricas no raster para factor com os MESMOS níveis do treino
for (cat_name in colunas_categoricas) {
  if (cat_name %in% names(stack_variaveis)) {
    stack_variaveis[[cat_name]] <- as.factor(stack_variaveis[[cat_name]])
    levels(stack_variaveis[[cat_name]]) <- data.frame(
      ID    = as.numeric(levels(treino[[cat_name]])),
      value = levels(treino[[cat_name]])
    )
  }
}

# 10.3 Rodar predição espacial
caminho_saida <- file.path(dir_resultados, "Mapa_Suscetibilidade.tif")

mapa_suscetibilidade <- terra::predict(
  stack_variaveis,
  modelo_final_treinado,
  type      = "prob",
  index     = 2,
  na.rm     = TRUE,
  filename  = caminho_saida,
  overwrite = TRUE,
  wopt      = list(datatype = "FLT4S")
)

# ==========================================================
# 11. VISUALIZAÇÃO RÁPIDA DO MAPA
# ==========================================================
plot(mapa_suscetibilidade, main = "Mapa de Suscetibilidade à Erosão Linear")
