from http.server import BaseHTTPRequestHandler, HTTPServer
import sys
out=sys.argv[1]
class H(BaseHTTPRequestHandler):
    def do_OPTIONS(s):
        s.send_response(204);s.send_header('Access-Control-Allow-Origin','*');s.send_header('Access-Control-Allow-Headers','*');s.send_header('Access-Control-Allow-Private-Network','true');s.end_headers()
    def do_POST(s):
        n=int(s.headers['Content-Length']);b=s.rfile.read(n)
        open(out,'wb').write(b)
        s.send_response(200);s.send_header('Access-Control-Allow-Origin','*');s.end_headers();s.wfile.write(b'ok')
HTTPServer(('127.0.0.1',8765),H).serve_forever()
