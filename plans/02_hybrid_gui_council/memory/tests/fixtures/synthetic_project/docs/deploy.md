# Deployment Guide

## Secrets

Store secrets in `/etc/aether/secrets.env` and load them with systemd credentials.
Never commit secrets to the repository.

## Service unit

Use the provided `aether.service` file. It runs the API worker under a dedicated user.
