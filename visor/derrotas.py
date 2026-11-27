"""Pré-calcula derrotas do visor em FASES_TREINO, nunca nas fases reservadas.

Exemplos:
    python -m visor.derrotas --modelo s1 --sementes 0:30
    python -m visor.derrotas --todos --sementes 0:30 --workers 2
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from pvz.ambiente import Ambiente
from pvz.divisao import FASES_TREINO

from .sessao import K_TICKS, MODELOS, carregar

SAIDA = Path(__file__).with_name('derrotas')


def calcular(modelo: str, inicio=0, fim=30, destino=None):
    import torch

    if modelo not in MODELOS:
        raise ValueError(f'modelo desconhecido: {modelo}')
    if not (0 <= inicio < fim <= 10_000):
        raise ValueError('use sementes de treino entre 0 e 9999')
    pol = carregar(modelo)
    derrotas, partidas = [], 0
    with torch.no_grad():
        for fase in FASES_TREINO:
            for semente in range(inicio, fim):
                amb = Ambiente(k=K_TICKS, formato='v2')
                amb.reset(fase, semente)
                acoes = []
                while not amb.fim:
                    logits, _ = pol(torch.from_numpy(amb.observar())[None])
                    acao = int(logits.argmax(dim=1).item())
                    amb.step(acao)
                    acoes.append(acao)
                partidas += 1
                if not amb.venceu:
                    derrotas.append({
                        'fase': ','.join(fase), 'semente': semente, 'venceu': False,
                        'dano': float(amb.dano_total / amb.fase.vida_total),
                        'decisoes': len(acoes), 'tick': int(amb.tick),
                    })
    caminho = Path(destino) if destino is not None else SAIDA / f'{modelo}.json'
    caminho.parent.mkdir(parents=True, exist_ok=True)
    conteudo = {'modelo': modelo, 'sementes': [inicio, fim],
                'partidas': partidas, 'derrotas': derrotas}
    caminho.write_text(json.dumps(conteudo, ensure_ascii=False, indent=2), encoding='utf-8')
    return {'modelo': modelo, 'partidas': partidas, 'derrotas': len(derrotas),
            'arquivo': str(caminho)}


def main(argv=None):
    parser = argparse.ArgumentParser(description='Salva derrotas em fases de treino')
    modelo = parser.add_mutually_exclusive_group(required=True)
    modelo.add_argument('--modelo', choices=sorted(MODELOS))
    modelo.add_argument('--todos', action='store_true')
    parser.add_argument('--sementes', default='0:30', help='intervalo início:fim, fim exclusivo')
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args(argv)
    inicio, fim = (int(v) for v in args.sementes.split(':', 1))
    modelos = list(MODELOS) if args.todos else [args.modelo]
    if len(modelos) == 1:
        print(calcular(modelos[0], inicio, fim))
    else:
        with ProcessPoolExecutor(max_workers=min(len(modelos), max(1, args.workers))) as executor:
            for resultado in executor.map(calcular, modelos, [inicio] * len(modelos), [fim] * len(modelos)):
                print(resultado)


if __name__ == '__main__':
    main()
