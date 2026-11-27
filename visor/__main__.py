"""Visor local de uma sessão PPO: python -m visor --porta 8000 --modelo s1."""
from __future__ import annotations

import argparse
import hashlib
import json
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import torch

from .sessao import MODELOS, Sessao, fases_disponiveis

HTML = Path(__file__).with_name('index.html')


def handler_para(sessao: Sessao):
    """Handler por servidor, isolando a sessão sem globais compartilhadas."""
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _responder(self, codigo: int, dados: object):
            corpo = json.dumps(dados, ensure_ascii=False, allow_nan=False).encode('utf-8')
            self.send_response(codigo)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(corpo)))
            self.end_headers()
            self.wfile.write(corpo)

        def do_GET(self):
            caminho = urlsplit(self.path).path
            try:
                if caminho in ('/', '/index.html'):
                    corpo = HTML.read_bytes()
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/html; charset=utf-8')
                    self.send_header('Content-Length', str(len(corpo)))
                    self.send_header('Cache-Control', 'no-store')
                    self.end_headers()
                    self.wfile.write(corpo)
                    return
                if caminho == '/api/estado':
                    return self._responder(200, sessao.estado())
                if caminho == '/api/opcoes':
                    return self._responder(200, {'modelos': list(MODELOS),
                                                'fases': fases_disponiveis()})
                if caminho == '/api/derrotas':
                    return self._responder(200, sessao.derrotas())
                self._responder(404, {'erro': 'rota não encontrada'})
            except (ValueError, KeyError, TypeError) as exc:
                self._responder(400, {'erro': str(exc)})
            except (OSError, RuntimeError) as exc:
                traceback.print_exc()
                self._responder(500, {'erro': f'{type(exc).__name__}: {exc}'})

        def do_POST(self):
            caminho = urlsplit(self.path).path
            if caminho not in ('/api/nova', '/api/agir', '/api/ir', '/api/modelo',
                               '/api/comparar_com', '/api/contrafactual'):
                return self._responder(404, {'erro': 'rota não encontrada'})
            try:
                tamanho = int(self.headers.get('Content-Length', 0))
                if not 0 < tamanho <= 65536:
                    raise ValueError('tamanho do pedido inválido')
                dados = json.loads(self.rfile.read(tamanho))
                if not isinstance(dados, dict):
                    raise ValueError('o corpo precisa ser um objeto JSON')
                if caminho == '/api/nova':
                    sessao.nova(dados['fase'], dados['semente'])
                elif caminho == '/api/agir':
                    sessao.agir(dados.get('acao'))
                elif caminho == '/api/ir':
                    sessao.ir(dados['t'])
                elif caminho == '/api/modelo':
                    sessao.trocar_modelo(dados['modelo'])
                elif caminho == '/api/comparar_com':
                    sessao.comparar_com(dados.get('modelo'))
                elif caminho == '/api/contrafactual':
                    return self._responder(200, sessao.contrafactual(dados['acao']))
                return self._responder(200, sessao.estado())
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                self._responder(400, {'erro': str(exc)})
            except (OSError, RuntimeError) as exc:
                traceback.print_exc()
                self._responder(500, {'erro': f'{type(exc).__name__}: {exc}'})
    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser(description='Visor do agente PPO PvZ')
    parser.add_argument('--porta', type=int, default=8000)
    parser.add_argument('--modelo', choices=sorted(MODELOS), default='s1')
    parser.add_argument('--threads', type=int, default=1,
                        help='threads de inferência na CPU (padrão: 1 para decisões individuais)')
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error('--threads precisa ser positivo')
    torch.set_num_threads(args.threads)
    with HTTPServer(('127.0.0.1', args.porta), handler_para(Sessao(args.modelo))) as servidor:
        caminho = MODELOS[args.modelo]
        print(f'Modelo real: {caminho} (CPU, somente inferência)', flush=True)
        print(f'SHA-256: {hashlib.sha256(caminho.read_bytes()).hexdigest()}', flush=True)
        print(f'Visor do agente: http://localhost:{servidor.server_address[1]}', flush=True)
        try:
            servidor.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
