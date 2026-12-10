# Q-MTL-XAI Clinical Backend (v4.2)

Modelos finales: SQI CNN v2.1 con abstención, isquemia E1 (12 derivaciones) y arritmias C1 (ensamble de 3 semillas).
Tareas: 'auto' (por defecto: 1 derivación → arritmia, 12 → isquemia), 'isquemia' (12 der., >= 10 s, mV) o 'arritmia' (1 der., 10 s a 5 min, mV).

Variables de entorno: SUPABASE_URL, SUPABASE_KEY, SECRET_KEY, GEMINI_API_KEY (opcional), GEMINI_MODEL (opcional).
