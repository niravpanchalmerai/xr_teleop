#!/usr/bin/env bash
# TLS certificate for the Vision Pro connection to this laptop.
#
#   make_avp_cert.sh            create or refresh the certificate for this laptop's IPs
#   make_avp_cert.sh --serve    also serve the public root certificate so Safari can install it
#
# The root key stays in ~/.config/xr_teleoperate, so when the laptop's IP changes
# rerun this script and the Vision Pro does not need to trust a new root.
set -euo pipefail

DIR="${XR_TELEOP_CERT_DIR:-$HOME/.config/xr_teleoperate}"
PORT=8013
mkdir -p "$DIR"
chmod 700 "$DIR"
umask 077

if [[ ! -f "$DIR/rootCA.key" ]]; then
  openssl genrsa -out "$DIR/rootCA.key" 2048 2>/dev/null
  openssl req -x509 -new -nodes -key "$DIR/rootCA.key" -sha256 -days 1825 \
    -subj "/CN=xr-teleoperate local root" \
    -addext "basicConstraints=critical,CA:TRUE" \
    -addext "keyUsage=critical,keyCertSign,cRLSign" \
    -out "$DIR/rootCA.pem"
  echo "created a new root certificate"
fi

mapfile -t IPS < <(ip -4 -o addr show scope global | awk '{split($4,a,"/"); print a[1]}' | grep -v '^172\.17\.')
SAN="DNS:localhost,IP:127.0.0.1"
for ip in "${IPS[@]}"; do SAN="$SAN,IP:$ip"; done

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
openssl genrsa -out "$WORK/key.pem" 2048 2>/dev/null
openssl req -new -key "$WORK/key.pem" -subj "/CN=xr-teleoperate" -out "$WORK/server.csr"
cat > "$WORK/ext.cnf" <<EOF
basicConstraints=CA:FALSE
keyUsage=critical,digitalSignature,keyEncipherment
extendedKeyUsage=serverAuth
subjectAltName=$SAN
EOF
# Apple rejects server certificates valid for more than 825 days.
openssl x509 -req -in "$WORK/server.csr" -CA "$DIR/rootCA.pem" -CAkey "$DIR/rootCA.key" \
  -CAcreateserial -out "$WORK/cert.pem" -days 365 -sha256 -extfile "$WORK/ext.cnf" 2>/dev/null
install -m 600 "$WORK/key.pem" "$DIR/key.pem"
install -m 644 "$WORK/cert.pem" "$DIR/cert.pem"
chmod 644 "$DIR/rootCA.pem"
echo "certificate written to $DIR for: $SAN"

if [[ "${1:-}" == "--serve" ]]; then
  for ip in "${IPS[@]}"; do echo "in Safari on the Vision Pro open  http://$ip:$PORT/rootCA.crt"; done
  echo "Ctrl-C when it has downloaded"
  exec python3 - "$DIR/rootCA.pem" "$PORT" <<'PY'
import http.server, sys
body = open(sys.argv[1], "rb").read()
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/rootCA.crt":
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/x-x509-ca-cert")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
try:
    http.server.ThreadingHTTPServer(("0.0.0.0", int(sys.argv[2])), Handler).serve_forever()
except KeyboardInterrupt:
    pass
PY
fi
