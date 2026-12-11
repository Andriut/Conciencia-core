# Demo de Scoring Crediticio

Demo con **datos simulados**. No usar para decisiones reales de crédito.
Edad y estado civil son variables sensibles que requieren revisión regulatoria.

- `GET /` página de prueba (formulario)
- `POST /evaluar` JSON con 15 campos -> score, banda, decisión y puntos por variable
- `GET /ejemplos` ejemplos bueno / medio / malo
- `GET /health` estado

Local: `pip install -r requirements.txt && python app.py`
Railway: `web: gunicorn app:app` (ver Procfile)
