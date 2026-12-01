FROM lighthouse-portal_auth

LABEL org.paper2skills.gate="p0-6i-b5-authorized-canary"

COPY wheelhouse/ /opt/p2s-wheelhouse/
COPY requirements.lock /opt/p2s-wheelhouse/requirements.lock
RUN python -m pip install \
      --disable-pip-version-check \
      --no-index \
      --find-links=/opt/p2s-wheelhouse \
      --require-hashes \
      -r /opt/p2s-wheelhouse/requirements.lock \
    && python -c "import cryptography; assert cryptography.__version__ == '50.0.0'" \
    && rm -rf /opt/p2s-wheelhouse

COPY portal_app.candidate.py /app/app.py
COPY portal_identity.py /app/portal_identity.py
COPY portal_identity_v2.py /app/portal_identity_v2.py
COPY portal_identity_issuer.py /app/portal_identity_issuer.py
COPY portal_identity_http.py /app/portal_identity_http.py
RUN python -m py_compile \
      /app/app.py \
      /app/portal_identity.py \
      /app/portal_identity_v2.py \
      /app/portal_identity_issuer.py \
      /app/portal_identity_http.py

WORKDIR /app
CMD ["python", "app.py"]
