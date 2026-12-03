FROM pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime

# Install basic utilities
RUN apt-get update \
    && apt-get install -y --no-install-recommends git sudo curl wget ca-certificates procps

# Allow pip to install into the container's system Python (PEP 668 on Ubuntu 24.04)
ENV PIP_BREAK_SYSTEM_PACKAGES=1

# Copy requirements.txt and install dependencies into the system Python environment
COPY requirements.txt /tmp/requirements.txt
COPY bayes-requirements.txt /tmp/bayes-requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt \
    && rm -f /tmp/requirements.txt

# Use existing UID/GID 1000 user (ubuntu on Ubuntu 24.04) if present, otherwise create it
ARG USERNAME=ubuntu
ARG USER_UID=1000
ARG USER_GID=$USER_UID

RUN if ! getent group $USER_GID >/dev/null 2>&1; then \
    groupadd --gid $USER_GID $USERNAME; \
    fi \
    && if ! id -u $USER_UID >/dev/null 2>&1; then \
    useradd --uid $USER_UID --gid $USER_GID -m $USERNAME -s /usr/bin/bash; \
    fi \
    && EXISTING_USER="$(id -nu $USER_UID)" \
    && echo "$EXISTING_USER ALL=(root) NOPASSWD:ALL" > "/etc/sudoers.d/$EXISTING_USER" \
    && chmod 0440 "/etc/sudoers.d/$EXISTING_USER"

# [Optional] Set the default user. Omit if you want to keep the default as root.
USER $USERNAME
