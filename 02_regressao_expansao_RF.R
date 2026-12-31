
# ==========================================================
# RANDOM FOREST REGRESSION
# PREDICAO DO COMPRIMENTO LONGITUDINAL DAS FEICOES EROSIVAS
# ==========================================================


# ==========================================================
# 1. PACOTES
# ==========================================================

library(sf)
library(terra)
library(dplyr)
library(tidymodels)
library(ranger)
library(vip)
library(ggplot2)

set.seed(123)

num_cores <- max(1, parallel::detectCores() - 1)


# ==========================================================
# 2. LEITURA DOS DADOS
# ==========================================================

# Shapefile das feicoes erosivas

vocorocas <- st_read(
  "G:/Mestrado_UFG/amostras_poligonos.shp"
)

# Pasta contendo os rasters

pasta_rasters <- "G:/Mestrado_UFG/VARIAVEIS/PADRONIZADOS"

lista_rasters <- list.files(
  pasta_rasters,
  pattern = "\\.tif$",
  full.names = TRUE
)

print(lista_rasters)

# Empilhamento

stack_variaveis <- rast(lista_rasters)

# Padronizacao dos nomes

names(stack_variaveis) <- make.names(
  names(stack_variaveis),
  unique = TRUE
)

print(names(stack_variaveis))


# ==========================================================
# 3. SISTEMA DE REFERENCIA
# ==========================================================

if (st_crs(vocorocas) != st_crs(crs(stack_variaveis))) {
  
  vocorocas <- st_transform(
    vocorocas,
    crs(stack_variaveis)
  )
  
}


# ==========================================================
# 4. EXTRAÇÃO DAS VARIAVEIS
# ==========================================================

# Identificar variaveis categoricas

variaveis_categoricas <- c(
  "PEDOLOGIA_IBGE",
  "USO_COBERTURA",
  "LITOLOGIA_IBGE"
)

# Conferir se todas existem

if (!all(variaveis_categoricas %in% names(stack_variaveis))) {
  stop("Uma ou mais variaveis categoricas nao foram encontradas.")
}

# Separar rasters continuos e categoricos

variaveis_continuas <- setdiff(
  names(stack_variaveis),
  variaveis_categoricas
)

stack_continuas <- stack_variaveis[[variaveis_continuas]]

stack_categoricas <- stack_variaveis[[variaveis_categoricas]]


# ----------------------------------------------------------
# 4.1 Extracao pela media - variaveis continuas
# ----------------------------------------------------------

valores_continuos <- terra::extract(
  stack_continuas,
  vect(vocorocas),
  fun = mean,
  na.rm = TRUE
)

valores_continuos <- valores_continuos |>
  select(-ID)


# ----------------------------------------------------------
# 4.2 Extracao pela moda - variaveis categoricas
# ----------------------------------------------------------

# Funcao para calcular a classe mais frequente

calcular_moda <- function(x, ...) {
  
  x <- x[!is.na(x)]
  
  if (length(x) == 0) {
    return(NA_real_)
  }
  
  frequencias <- table(x)
  
  as.numeric(names(frequencias)[which.max(frequencias)])
  
}

valores_categoricos <- terra::extract(
  stack_categoricas,
  vect(vocorocas),
  fun = calcular_moda,
  na.rm = TRUE
)

valores_categoricos <- valores_categoricos |>
  select(-ID)


# ----------------------------------------------------------
# 4.3 Construir base de modelagem
# ----------------------------------------------------------

dados <- bind_cols(
  
  st_drop_geometry(vocorocas),
  
  valores_continuos,
  
  valores_categoricos
  
)

# Remover identificador

dados <- dados |>
  select(-any_of("fid"))

# Transformar variaveis categoricas em fatores

for (v in variaveis_categoricas) {
  
  dados[[v]] <- factor(dados[[v]])
  
}

# Variavel resposta

dados$height <- as.numeric(dados$height)

summary(dados$height)


# ==========================================================
# 5. ANALISE DESCRITIVA
# ==========================================================

# Diagnostico dos NA

sort(
  colSums(is.na(dados)),
  decreasing = TRUE
)

# Remover registros incompletos

dados <- na.omit(dados)

dim(dados)

summary(dados)

# Estatisticas descritivas

summary(dados$height)

sd(dados$height)

var(dados$height)

median(dados$height)


# Histograma

ggplot(dados, aes(x = height)) +
  
  geom_histogram(
    bins = 30,
    fill = "steelblue",
    color = "black"
  ) +
  
  theme_minimal() +
  
  labs(
    title = "Distribuição do comprimento das erosões",
    x = "comprimento (m)",
    y = "Frequência"
  )


# Boxplot

ggplot(dados, aes(y = height)) +
  
  geom_boxplot(fill = "tomato") +
  
  theme_minimal() +
  
  labs(
    title = "Distribuição do comprimento das erosões",
    y = "comprimento (m)"
  )



# ==========================================================
# 6. DIVISAO TREINO E TESTE
# ==========================================================

set.seed(123)

divisao <- initial_split(
  dados,
  prop = 0.70
)

treino <- training(divisao)

teste <- testing(divisao)

dim(treino)

dim(teste)


# ==========================================================
# 7. RECEITA DE PRE-PROCESSAMENTO
# ==========================================================

rec <- recipe(
  height ~ .,
  data = treino
) %>%
  
  # Tratar categorias ausentes
  
  step_unknown(
    all_nominal_predictors()
  ) %>%
  
  # Tratar categorias novas
  
  step_novel(
    all_nominal_predictors()
  ) %>%
  
  # Transformar fatores em variaveis dummy
  
  step_dummy(
    all_nominal_predictors()
  ) %>%
  
  # Remover preditores sem variabilidade
  
  step_zv(
    all_predictors()
  )


# ==========================================================
# 8. NUMERO DE PREDITORES APOS O PRE-PROCESSAMENTO
# ==========================================================

receita_preparada <- prep(
  rec,
  training = treino
)

dados_processados <- bake(
  receita_preparada,
  new_data = NULL
)

# Numero de preditores, excluindo height

numero_preditores <- ncol(dados_processados) - 1

print(numero_preditores)

if (numero_preditores < 1) {
  stop("Nenhum preditor disponivel apos o pre-processamento.")
}


# ==========================================================
# 9. VALIDACAO CRUZADA
# ==========================================================

set.seed(123)

folds <- vfold_cv(
  treino,
  v = 10
)


# ==========================================================
# 10. DEFINICAO DO RANDOM FOREST
# ==========================================================

rf_modelo <- rand_forest(
  
  trees = 500,
  
  mtry = tune(),
  
  min_n = tune()
  
) %>%
  
  set_engine(
    
    "ranger",
    
    importance = "permutation",
    
    num.threads = num_cores
    
  ) %>%
  
  set_mode("regression")


# ==========================================================
# 11. WORKFLOW
# ==========================================================

workflow_rf <- workflow() %>%
  
  add_recipe(rec) %>%
  
  add_model(rf_modelo)


# ==========================================================
# 12. GRADE DE HIPERPARAMETROS
# ==========================================================

# mtry limitado ao numero real de preditores

limite_inferior <- min(5, numero_preditores)

parametros <- grid_regular(
  
  mtry(
    range = c(
      limite_inferior,
      numero_preditores
    )
  ),
  
  min_n(
    range = c(2, 20)
  ),
  
  levels = 5
  
)

print(parametros)


# ==========================================================
# 13. OTIMIZACAO DOS HIPERPARAMETROS
# ==========================================================

set.seed(123)

ajuste <- tune_grid(
  
  workflow_rf,
  
  resamples = folds,
  
  grid = parametros,
  
  metrics = metric_set(
    rmse,
    mae,
    rsq
  ),
  
  control = control_grid(
    save_pred = TRUE
  )
  
)

# Resultados da otimizacao

collect_metrics(ajuste)

show_best(
  ajuste,
  metric = "rmse"
)


# ==========================================================
# 14. SALVAR RESULTADOS DA OTIMIZACAO
# ==========================================================

saveRDS(
  
  ajuste,
  
  "G:/Mestrado_UFG/RESULTADOS/RESULTADOS_PARCIAIS/expansao/ajuste_regressao.rds"
  
)


# ==========================================================
# 15. SELECAO DOS MELHORES HIPERPARAMETROS
# ==========================================================

melhor <- select_best(
  
  ajuste,
  
  metric = "rmse"
  
)

print(melhor)


# ==========================================================
# 16. TREINAMENTO FINAL
# ==========================================================

workflow_final <- finalize_workflow(
  
  workflow_rf,
  
  melhor
  
)

modelo_final <- fit(
  
  workflow_final,
  
  data = treino
  
)


# ==========================================================
# 17. PREDICAO NO CONJUNTO DE TESTE
# ==========================================================

resultado <- predict(
  
  modelo_final,
  
  new_data = teste
  
) %>%
  
  bind_cols(teste)


# ==========================================================
# 18. METRICAS DE DESEMPENHO
# ==========================================================

metricas <- metric_set(
  
  rmse,
  mae,
  rsq
  
)

resultado_metricas <- metricas(
  
  resultado,
  
  truth = height,
  
  estimate = .pred
  
)

print(resultado_metricas)


# ==========================================================
# 19. OBSERVADO X PREDITO
# ==========================================================

ggplot(
  
  resultado,
  
  aes(
    x = height,
    y = .pred
  )
  
) +
  
  geom_point(
    color = "steelblue",
    alpha = 0.6,
    size = 2
  ) +
  
  geom_abline(
    intercept = 0,
    slope = 1,
    colour = "red",
    linewidth = 1
  ) +
  
  geom_smooth(
    method = "lm",
    se = FALSE,
    colour = "black",
    linewidth = 1
  ) +
  
  theme_minimal() +
  
  labs(
    title = "Comprimento observado x predito",
    x = "Observado (m)",
    y = "Predito (m)"
  )


# ==========================================================
# 20. ANALISE DOS RESIDUOS
# ==========================================================

resultado$residuo <- resultado$height - resultado$.pred

summary(resultado$residuo)


# Histograma dos residuos

ggplot(
  resultado,
  aes(x = residuo)
) +
  
  geom_histogram(
    bins = 30,
    fill = "tomato",
    color = "black"
  ) +
  
  theme_minimal() +
  
  labs(
    title = "Distribuição dos resíduos",
    x = "Resíduo (m)",
    y = "Frequência"
  )


# ==========================================================
# 21. IMPORTANCIA DAS VARIAVEIS
# ==========================================================

modelo_rf <- extract_fit_parsnip(modelo_final)

vip(
  
  modelo_rf$fit,
  
  num_features = 20,
  
  geom = "col",
  
  fill = "darkred"
  
) +
  
  theme_minimal() +
  
  labs(
    
    title = "Importância das variáveis",
    
    x = "Importância por permutação",
    
    y = NULL
    
  )


# ==========================================================
# 22. PREDICAO ESPACIAL
# ==========================================================

# Identificar as variaveis categoricas no raster

# Conferir os nomes das camadas

print(names(stack_variaveis))

# Conferir se todos os preditores estao presentes

variaveis_esperadas <- setdiff(
  names(treino),
  "height"
)

faltantes <- setdiff(
  variaveis_esperadas,
  names(stack_variaveis)
)

if (length(faltantes) > 0) {
  
  stop(
    paste(
      "Variaveis ausentes:",
      paste(faltantes, collapse = ", ")
    )
  )
  
}

# Reorganizar camadas conforme a base de treinamento

stack_variaveis <- stack_variaveis[[variaveis_esperadas]]


# ----------------------------------------------------------
# 22.1 Funcao de predicao espacial
# ----------------------------------------------------------

# Recuperar niveis dos fatores utilizados no treinamento

niveis_fatores <- lapply(
  
  treino[variaveis_categoricas],
  
  levels
  
)

# Funcao para preparar os dados e realizar a predicao

predicao_raster <- function(modelo, data, ...) {
  
  novos_dados <- as.data.frame(data)
  
  # Reconstituir fatores com os mesmos niveis do treinamento
  
  for (v in variaveis_categoricas) {
    
    if (v %in% names(novos_dados)) {
      
      novos_dados[[v]] <- factor(
        
        as.character(novos_dados[[v]]),
        
        levels = niveis_fatores[[v]]
        
      )
      
    }
    
  }
  
  # Aplicar o workflow completo:
  # receita + transformacao + modelo
  
  previsoes <- predict(
    
    modelo,
    
    new_data = novos_dados
    
  )
  
  return(previsoes$.pred)
  
}


# ----------------------------------------------------------
# 22.2 Gerar mapa de height
# ----------------------------------------------------------

mapa_comprimento <- terra::predict(
  
  stack_variaveis,
  
  modelo_final,
  
  fun = predicao_raster,
  
  filename = "G:/Mestrado_UFG/RESULTADOS/RESULTADOS_PARCIAIS/expansao/Mapa_height_RF.tif",
  
  na.rm = TRUE,
  
  overwrite = TRUE,
  
  wopt = list(
    
    datatype = "FLT4S",
    
    gdal = "COMPRESS=LZW"
    
  )
  
)


# ==========================================================
# 23. ESTATISTICAS DO MAPA
# ==========================================================

estatisticas_mapa <- global(
  
  mapa_comprimento,
  
  fun = c(
    "min",
    "max",
    "mean",
    "sd"
  ),
  
  na.rm = TRUE
  
)

print(estatisticas_mapa)


# ==========================================================
# 24. DISTRIBUICAO ESPACIAL DOS VALORES PREDITOS
# ==========================================================

hist(
  
  mapa_comprimento,
  
  main = "Distribuicao dar heights previstas",
  
  xlab = "height (m²)",
  
  col = "lightblue"
  
)


# ==========================================================
# 25. SALVAR MODELO E RESULTADOS
# ==========================================================

# Modelo final

saveRDS(
  
  modelo_final,
  
  "G:/Mestrado_UFG/modelo_RF_regressao.rds"
  
)

# Melhores hiperparametros

saveRDS(
  
  melhor,
  
  "G:/Mestrado_UFG/RESULTADOS/RESULTADOS_PARCIAIS/expansao/melhores_hiperparametros.rds"
  
)

# Metricas

saveRDS(
  
  resultado_metricas,
  
  "G:/Mestrado_UFG/RESULTADOS/RESULTADOS_PARCIAIS/expansao/metricas_regressao.rds"
  
)

# Resultados de teste

saveRDS(
  
  resultado,
  
  "G:/Mestrado_UFG/RESULTADOS/RESULTADOS_PARCIAIS/expansao/resultados_teste.rds"
  
)


# ==========================================================
# FIM
# ==========================================================
