#!/bin/bash
# Generate self-signed SSL certificate for HTTPS
cd ~/GaussianAvatarsEY
openssl req -x509 -newkey rsa:4096 -nodes -out cert.pem -keyout key.pem -days 365     -subj "/CN=localhost/O=GaussianAvatars/C=IL"
echo "SSL certificate generated: cert.pem, key.pem"
