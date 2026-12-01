FROM lighthouse-portal_auth:latest

LABEL org.paper2skills.gate="p0-6i-b6-exact-portal-rollback"

COPY portal_app.baseline.py /app/app.py
RUN python -m py_compile /app/app.py
WORKDIR /app
