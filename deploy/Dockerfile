FROM python:3.12-slim
COPY dist/*.whl /tmp/
RUN set -eu; set -- /tmp/*.whl; [ "$#" -eq 1 ]; pip install --no-cache-dir "$1" && rm -f /tmp/*.whl
COPY deploy/cuproof-install /usr/local/bin/cuproof-install
ENV HOME=/tmp
USER 65532:65532
ENTRYPOINT ["cuproof"]
