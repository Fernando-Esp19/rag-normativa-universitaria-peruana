# Modelos de efectos mixtos del experimento factorial 4 x 3 x 3
# Creado por Claude el 23/12/2026. BORRADOR SIN EJECUTAR: en el entorno donde se escribió no había R.
# Probar primero con experiment_generation_level.csv del piloto o de la simulación.
#
# Paquetes: install.packages(c("glmmTMB", "emmeans", "readr", "dplyr"))
#
# Decisiones pendientes (consultar con el asesor antes de ver resultados):
#   1. Estructura de efectos aleatorios: aquí consulta anidada en documento, más universidad.
#      Con solo 3 universidades, su varianza se estima mal; alternativa: universidad como efecto fijo.
#   2. Interacciones: se incluyen las de los tres factores y la del tamaño con el tipo estructural
#      (pregunta de la tesis). Si el modelo no converge, simplificar desde la triple interacción.
#   3. Factores tratados como categóricos (niveles del diseño), no como numéricos.
#   4. El tipo estructural está confundido con la longitud del documento (los tabulares son cortos).
#      Opción recomendada: añadir log(gold_doc_tokens) como covariable (ver m_rec_long).
#   5. El tipo de pregunta (question_type) también sigue al tipo estructural (todas las de fecha son tabulares).
#      Reportar resultados por tipo de pregunta en el material suplementario; incluirlo en el modelo
#      puede no converger por la colinealidad con structural_type.

library(readr)
library(dplyr)
library(glmmTMB)
library(emmeans)

d <- read_csv("experiment_generation_level.csv", show_col_types = FALSE) |>
  mutate(
    chunk_size = factor(chunk_size, levels = c(200, 400, 800, 1600)),
    overlap = factor(overlap, levels = c(0, 25, 50)),
    k_val = factor(k_val, levels = c(3, 5, 10)),
    structural_type = factor(structural_type),
    question_id = factor(question_id),
    gold_doc = factor(gold_doc_filename),
    university = factor(university)
  )

con <- d |> filter(question_class == "con_soporte")
sin <- d |> filter(question_class == "sin_soporte")

# 1) Exactitud de recuperación (0/1): logístico mixto, solo consultas con soporte
m_rec <- glmmTMB(
  retrieval_accuracy ~ chunk_size * overlap * k_val + chunk_size:structural_type + structural_type +
    (1 | gold_doc / question_id) + (1 | university),
  family = binomial, data = con
)
summary(m_rec)

# 1b) Igual que m_rec, controlando la longitud del documento de referencia
m_rec_long <- glmmTMB(
  retrieval_accuracy ~ chunk_size * overlap * k_val + chunk_size:structural_type + structural_type +
    log(gold_doc_tokens) + (1 | gold_doc / question_id) + (1 | university),
  family = binomial, data = con
)
summary(m_rec_long)

# 2) Abstención correcta en consultas sin soporte (0/1): logístico mixto
m_abs <- glmmTMB(
  abstention_correct ~ chunk_size + overlap + k_val + (1 | question_id) + (1 | university),
  family = binomial, data = sin
)
summary(m_abs)

# 3) Fidelidad (proporción en [0, 1]): beta mixto. Se transforma para excluir 0 y 1
#    (Smithson y Verkuilen, 2006; verificar la referencia antes de citarla).
n <- sum(!is.na(con$faithfulness_score))
con_f <- con |> filter(!is.na(faithfulness_score)) |>
  mutate(fid = (faithfulness_score * (n - 1) + 0.5) / n)
m_fid <- glmmTMB(
  fid ~ chunk_size * overlap * k_val + structural_type + (1 | gold_doc / question_id),
  family = beta_family(), data = con_f
)
summary(m_fid)

# 4) Latencia (segundos): lineal mixto sobre el logaritmo
m_lat <- glmmTMB(
  log(latency_seconds) ~ chunk_size * overlap * k_val + (1 | question_id),
  family = gaussian, data = d
)
summary(m_lat)

# Comparaciones entre niveles con corrección de Holm
emmeans(m_rec, pairwise ~ chunk_size, type = "response", adjust = "holm")
emmeans(m_rec, pairwise ~ chunk_size | structural_type, type = "response", adjust = "holm")
emmeans(m_rec, pairwise ~ k_val, type = "response", adjust = "holm")
emmeans(m_rec, pairwise ~ overlap, type = "response", adjust = "holm")
