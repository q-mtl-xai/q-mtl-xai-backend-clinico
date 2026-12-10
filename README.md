# Q-MTL-XAI Clinical Backend (v4.4)

Modelos finales: SQI CNN v2.1 con abstención, isquemia E1 (12 derivaciones) y arritmias C1 (ensamble de 3 semillas).
Tareas: 'auto' (por defecto: 1 derivación → arritmia, 12 → isquemia), 'isquemia' (12 der., >= 10 s, mV) o 'arritmia' (1 der., 10 s a 5 min, mV).

XAI (validado en el notebook 07 v3.1):
- Isquemia: saliency + explicación por partes (campo explicacion_partes): cada parte del ECG (4 grupos de derivaciones
  × P, QRS, ST, T) se reemplaza por la de un latido normal de referencia (plantilla_normal_isq.npz) y se informa lo que
  más pesó y la P(isquemia) que quedaría si esa parte fuera normal. Si el resultado es normal pero cerca del umbral
  (P >= 0.25), se informa qué parte acerca el ECG a isquemia.
- Arritmias: saliency del ensamble de 3 semillas.

Variables de entorno: SUPABASE_URL, SUPABASE_KEY, SECRET_KEY, GEMINI_API_KEY (opcional), GEMINI_MODEL (opcional),
ARR_XAI_ENSAMBLE (opcional, "0" = saliency con una sola semilla), ISQ_XAI_PARTES (opcional, "0" = sin explicación por partes).
