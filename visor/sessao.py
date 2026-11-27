"""A sessão do visor: uma partida do agente PPO (cnn1d v2a) decisão a decisão, com volta no
tempo, jogada forçada e contrafactual (a análise de erros da seção 2.7, uma decisão por vez).

O agente só recebe `observar()` e `mascara()`, como no treino. O desenho lê o estado do jogo
(como o pvz/render.py), mas nunca os zumbis futuros (`fase.spawns`): a tela mostra só o que já
entrou no gramado.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from desafio3.modelo import CNN1D, mascara_da_entrada
from pvz import config as C
from pvz.ambiente import ESPERAR, N_CELULAS, Ambiente, decodificar_acao
from pvz.divisao import FASES_TESTE, FASES_TREINO, SEMENTES_TESTE, SEMENTES_TREINO, VITRINE

RAIZ = Path(__file__).resolve().parent.parent
K_TICKS = 20        # o k do treino da v2a (rl/logs/lab-f1-v2a-s*/config.json)
MODELOS = {f"s{s}": RAIZ / f"rl/logs/lab-f1-v2a-s{s}/modelo.pt" for s in (1, 2, 3, 4, 6)}


class Politica(nn.Module):
    """A mesma leitura do rl/ppo.py: logits = A da cnn1d (mascarados), V = cabeca_v.
    Copiada porque o rl.ppo importa lab.processos, que só carrega no Windows."""

    def __init__(self):
        super().__init__()
        self.rede = CNN1D()

    def forward(self, x):
        r = self.rede
        h = r.tronco(x)[-1]
        g = h.mean(dim=(2, 3))
        logits = torch.cat([r.cabeca_q(h).flatten(1), r.cabeca_esperar(g)], dim=1)
        return logits.masked_fill(~mascara_da_entrada(x), -1e9), r.cabeca_v(g)[:, 0]


def carregar(modelo):
    if modelo not in MODELOS:
        raise ValueError(f"modelo desconhecido: {modelo}; opções: {sorted(MODELOS)}")
    pol = Politica()
    pol.load_state_dict(torch.load(MODELOS[modelo], map_location="cpu", weights_only=True), strict=True)
    return pol.eval().requires_grad_(False)


def rotulo(acao):
    d = decodificar_acao(acao)
    if d is None:
        return "esperar"
    planta, faixa, coluna = d
    return f"{C.PLANTAS[planta].nome} em faixa {faixa + 1}, coluna {coluna + 1}"


def fases_disponiveis():
    """Catálogo único para a API e validação, derivado da divisão original.

    As seis combinações de teste já foram avaliadas em 27/10/2026.
    O visor permite demonstração posterior, sem registrar avaliação científica.
    """
    def opcao(fase, rotulo, grupo, tipo, semente, minimo, maximo, fixa=False):
        return {"rotulo": rotulo, "fase": ",".join(fase), "grupo": grupo, "tipo": tipo,
                "semente": semente, "semente_min": minimo, "semente_max": maximo,
                "semente_fixa": fixa}

    out = [opcao(f, f"Vitrine {i}: {' - '.join(f)}", "Vitrine", "vitrine", s, s, s, True)
           for i, (f, s) in enumerate(VITRINE, 1)]
    fases_vitrine = {f for f, _ in VITRINE}
    out += [opcao(f, f"Teste {i}: {' - '.join(f)}", "Teste — outras combinações", "teste",
                  SEMENTES_TESTE.start, SEMENTES_TESTE.start, SEMENTES_TESTE.stop - 1)
            for i, f in enumerate(FASES_TESTE, 1) if f not in fases_vitrine]
    out += [opcao(f, " - ".join(f), "Treinamento", "treino",
                  SEMENTES_TREINO.start, SEMENTES_TREINO.start, SEMENTES_TREINO.stop - 1)
            for f in FASES_TREINO]
    return out


@dataclass
class No:
    """Uma decisão: o jogo ANTES dela, o que a política pensa ali e a ação que foi tomada."""
    amb: Ambiente
    logits: np.ndarray
    v: float
    acao: int | None = None       # preenchida quando alguém joga a partir deste nó
    forcada: bool = False         # a ação tomada não foi a escolha do agente
    recompensa: float = 0.0

    @property
    def escolha(self):
        return int(self.logits.argmax())


class Sessao:
    def __init__(self, modelo="s1"):
        self.modelo = modelo
        self.pol = carregar(modelo)
        self.outro = None
        self.outro_partida = None
        fase, semente = VITRINE[0]
        self.nova(fase, semente)

    @torch.no_grad()
    def _pensar(self, amb, pol=None):
        logits, v = (pol or self.pol)(torch.from_numpy(amb.observar())[None])
        return logits[0].detach().cpu().numpy().astype(np.float64), float(v[0].item())

    def comparar_com(self, modelo):
        """Outro modelo para comparar (None desliga): a escolha dele em cada decisão da linha do
        tempo atual e a partida que ele joga sozinho desde o início."""
        if not modelo:
            self.outro = self.outro_partida = None
            return
        self.outro = (modelo, carregar(modelo))
        self._jogar_outro()

    def _jogar_outro(self):
        if self.outro is None:
            return
        amb, acoes = self.nos[0].amb.clonar(), []
        while not amb.fim:
            acoes.append(int(self._pensar(amb, self.outro[1])[0].argmax()))
            amb.step(acoes[-1])
        self.outro_partida = {"acoes": acoes, "venceu": bool(amb.venceu),
                             "dano": amb.dano_total / amb.fase.vida_total}

    @torch.no_grad()
    def _estado_outro(self):
        nome, pol = self.outro
        obs = torch.from_numpy(np.stack([n.amb.observar() for n in self.nos]))
        logits = pol(obs)[0]
        p = torch.softmax(logits[self.i], 0)
        escolhas = logits.argmax(1).tolist()
        acoes = self.outro_partida["acoes"]
        # Diferença entre escolhas independentes dos modelos no mesmo nó,
        # não entre a trajetória alternativa e a do usuário.
        divergencia = next((t for t, (a, n) in enumerate(zip(escolhas, self.nos))
                            if a != n.escolha), None)
        return {"modelo": nome, "escolha": escolhas[self.i], "rotulo": rotulo(escolhas[self.i]),
                "prob": float(p[escolhas[self.i]]), "prob_da_escolha_daqui": float(p[self.atual.escolha]),
                "discorda": [e != n.escolha for e, n in zip(escolhas, self.nos)],
                "partida": {"venceu": self.outro_partida["venceu"], "dano": self.outro_partida["dano"],
                            "decisoes": len(acoes), "divergencia": divergencia}}

    def _no(self, amb):
        logits, v = self._pensar(amb)
        return No(amb, logits, v)

    def trocar_modelo(self, modelo):
        """Troca a rede e recomeça a partida atual (os V e logits antigos são de outra rede)."""
        self.pol, self.modelo = carregar(modelo), modelo
        if self.outro and self.outro[0] == modelo:
            self.outro = self.outro_partida = None
        self.nova(self.fase, self.semente)

    def nova(self, fase, semente):
        fase = tuple(c.strip() for c in fase.split(",")) if isinstance(fase, str) else tuple(fase)
        semente = int(semente)
        opcao = next((f for f in fases_disponiveis() if f["fase"] == ",".join(fase)), None)
        if opcao is None:
            raise ValueError("fase indisponível no visor")
        if opcao["semente_fixa"] and semente != opcao["semente"]:
            raise ValueError(f'a vitrine usa semente fixa: {opcao["semente"]}')
        if not opcao["semente_min"] <= semente <= opcao["semente_max"]:
            raise ValueError(f'use sementes de {opcao["tipo"]} entre '
                             f'{opcao["semente_min"]} e {opcao["semente_max"]}')
        amb = Ambiente(k=K_TICKS, formato="v2")
        amb.reset(fase, int(semente))
        self.fase, self.semente = fase, int(semente)
        self.nos = [self._no(amb)]
        self.i = 0
        self._jogar_outro()

    @property
    def atual(self):
        return self.nos[self.i]

    def agir(self, acao=None):
        """Joga no nó atual (None = a escolha do agente) e descarta o futuro antigo."""
        no = self.atual
        if no.amb.fim:
            raise ValueError("a partida acabou; volte no tempo ou comece outra")
        acao = no.escolha if acao is None else int(acao)
        if not no.amb.acao_valida(acao):
            raise ValueError(f"jogada inválida agora: {acao}")
        prox = no.amb.clonar()
        _, r, _ = prox.step(acao)
        del self.nos[self.i + 1:]
        no.acao, no.forcada, no.recompensa = acao, acao != no.escolha, r
        self.nos.append(self._no(prox))
        self.i += 1

    def ir(self, t):
        if not 0 <= int(t) < len(self.nos):
            raise ValueError(f"decisão fora da linha do tempo: {t}")
        self.i = int(t)

    def _ate_o_fim(self, amb, pol=None):
        """Joga com o agente (guloso, determinístico) até o fim, num clone."""
        amb = amb.clonar()
        decisoes = 0
        while not amb.fim:
            amb.step(int(self._pensar(amb, pol)[0].argmax()))
            decisoes += 1
        return {"venceu": bool(amb.venceu), "dano": amb.dano_total / amb.fase.vida_total,
                "decisoes": decisoes, "tick": amb.tick}

    def contrafactual(self, acao):
        """A partir do nó atual: a escolha do agente x acao, cada uma seguida pelo agente até o fim."""
        no = self.atual
        if no.amb.fim:
            raise ValueError("a partida acabou")
        acao = int(acao)
        if not no.amb.acao_valida(acao):
            raise ValueError(f"jogada inválida agora: {acao}")
        out = {}
        for chave, a in (("agente", no.escolha), ("alternativa", acao)):
            amb = no.amb.clonar()
            amb.step(a)
            r = self._ate_o_fim(amb)
            r["decisoes"] += 1
            out[chave] = {"acao": a, "rotulo": rotulo(a), **r}
        return out

    def estado(self):
        no, amb = self.atual, self.atual.amb
        p = np.exp(no.logits - no.logits.max())
        p /= p.sum()
        ent = float(-(p[p > 0] * np.log(p[p > 0])).sum())
        mascara = amb.mascara()
        top = np.flatnonzero(mascara)[np.argsort(-p[mascara])[:5]]
        bloqueio = []
        for t, tp in enumerate(C.PLANTAS):
            motivo = "recarga" if amb.recargas[t] else "sol" if amb.sol < tp.custo else ""
            bloqueio.append({"nome": tp.nome, "simbolo": tp.simbolo, "custo": tp.custo,
                             "motivo": motivo, "recarga": amb.recargas[t], "recarga_total": tp.recarga})
        return {
            "fase": list(self.fase), "semente": self.semente, "modelo": self.modelo,
            "i": self.i, "n": len(self.nos), "fim": amb.fim, "venceu": amb.venceu,
            "jogo": {
                "tick": amb.tick, "sol": amb.sol,
                "progresso": min(1.0, amb.tick / max(1, amb.fase.duracao)),
                "dano": amb.dano_total / amb.fase.vida_total,
                "plantas": [{"tipo": q.tipo, "faixa": q.faixa, "coluna": q.coluna,
                             "vida": q.vida / C.PLANTAS[q.tipo].vida} for q in amb.plantas],
                "zumbis": [{"tipo": z.tipo, "faixa": f, "x": z.x,
                            "vida": z.vida / C.ZUMBIS[z.tipo].vida}
                           for f, lista in enumerate(amb.zumbis) for z in lista],
                "plantas_info": bloqueio,
            },
            "mente": {
                "probs": [float(x) for x in p], "mascara": mascara.tolist(),
                "v": no.v, "entropia": ent, "n_efetivo": float(np.exp(ent)),
                "escolha": no.escolha, "rotulo_escolha": rotulo(no.escolha),
                "top": [{"acao": int(a), "prob": float(p[a]), "rotulo": rotulo(int(a))} for a in top],
            },
            "tomada": None if no.acao is None else
                {"acao": no.acao, "rotulo": rotulo(no.acao), "forcada": no.forcada},
            "linha": [{"v": n.v, "acao": n.acao, "forcada": n.forcada, "recompensa": n.recompensa,
                       "rotulo": None if n.acao is None else rotulo(n.acao)} for n in self.nos],
            "entrada": amb.observar().tolist(),
            "outro": self._estado_outro() if self.outro else None,
        }

    def derrotas(self):
        arq = Path(__file__).parent / "derrotas" / f"{self.modelo}.json"
        return json.loads(arq.read_text(encoding="utf-8"))["derrotas"] if arq.exists() else []


assert ESPERAR == C.FAIXAS * C.COLUNAS * len(C.PLANTAS) and N_CELULAS == C.FAIXAS * C.COLUNAS
