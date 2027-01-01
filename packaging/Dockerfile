ARG BASE=quay.io/pypa/manylinux_2_28_x86_64
FROM ${BASE}
ARG SSL_VERSION=3.5.4
ARG SSL_SHA256=967311f84955316969bdb1d8d4b983718ef42338639c621ec4c34fddef355e99
RUN dnf -q -y --setopt=install_weak_deps=False --disablerepo='*' --enablerepo=baseos,appstream,powertools install zlib-static zlib-devel perl-interpreter perl-IPC-Cmd perl-Digest-SHA perl-Time-Piece
RUN curl -fsSLo /tmp/ssl.tgz https://github.com/openssl/openssl/releases/download/openssl-${SSL_VERSION}/openssl-${SSL_VERSION}.tar.gz \
 && echo "${SSL_SHA256}  /tmp/ssl.tgz" | sha256sum -c - \
 && mkdir /tmp/ssl && tar -xzf /tmp/ssl.tgz -C /tmp/ssl --strip-components=1 && cd /tmp/ssl \
 && ./Configure --prefix=/opt/ssl --libdir=lib no-shared no-tests no-apps no-docs no-module -fPIC >/dev/null \
 && make -s -j"$(nproc)" build_libs >/dev/null && make -s install_dev >/dev/null && rm -rf /tmp/ssl /tmp/ssl.tgz
RUN /opt/python/cp312-cp312/bin/pip install -q build auditwheel patchelf
