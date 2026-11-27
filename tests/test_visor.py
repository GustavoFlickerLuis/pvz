"""Contrato com dublês e integração real em subprocessos, sem treinamento."""
import copy
import importlib
import json
from pathlib import Path
import subprocess
import sys
import threading
import types
from dataclasses import dataclass
from http.server import HTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest
import torch


@dataclass(frozen=True)
class Tipo:
    nome: str
    simbolo: str
    custo: int = 50
    recarga: int = 4
    vida: int = 300


@dataclass
class P:
    tipo: int
    faixa: int
    coluna: int
    vida: int = 300

    @property
    def armada(self):
        return False


class AmbienteFalso:
    def __init__(self, k=20, formato='v2'):
        assert k == 20 and formato == 'v2'
        self.k = k

    def reset(self, fase, semente=0):
        self.fase = types.SimpleNamespace(duracao=160, vida_total=100, spawns=())
        self.tick = 0
        self.sol = 100
        self.recargas = [0] * 5
        self.grade = [[None] * 9 for _ in range(5)]
        self.plantas = []
        self.zumbis = [[] for _ in range(5)]
        self.dano_total = 0
        self.fim = False
        self.venceu = None
        self.semente = semente
        self.ultima = None
        return self.observar()

    def observar(self):
        x = np.zeros((25, 5, 9), dtype=np.float32)
        x[11] = min(self.sol / 200, 5)
        x[17] = self.tick / 160
        for p in self.plantas:
            x[p.tipo, p.faixa, p.coluna] = 1
        x[20:] = self.mascara()[:225].reshape(5, 5, 9)
        return x

    def mascara(self):
        m = np.zeros(226, dtype=bool)
        for p in range(5):
            if self.sol >= 50 and self.recargas[p] == 0:
                m[p*45:(p+1)*45] = np.asarray([[q is None for q in row] for row in self.grade]).ravel()
        m[225] = True
        return m

    def acao_valida(self, acao):
        return isinstance(acao, int) and 0 <= acao <= 225 and bool(self.mascara()[acao])

    def step(self, acao):
        if self.fim:raise RuntimeError('partida acabou')
        if not self.acao_valida(acao):raise ValueError('ação inválida')
        if acao != 225:
            p, cel = divmod(acao,45)
            f,c = divmod(cel,9)
            planta = P(p,f,c)
            self.grade[f][c] = planta
            self.plantas.append(planta)
            self.sol -= 50
            self.dano_total += 5
        self.tick += self.k
        self.recargas = [max(0,n-1) for n in self.recargas]
        if self.tick >= 120:
            self.fim = True
            self.venceu = self.dano_total >= 10
        return self.observar(), .1, self.fim

    def clonar(self):
        return copy.deepcopy(self)


def modulo_falso(monkeypatch):
    """Injeta somente no processo dos testes: não existe no código de produção."""
    config = types.ModuleType('pvz.config')
    config.FAIXAS = 5
    config.COLUNAS = 9
    config.PLANTAS = tuple(Tipo(a,b) for a,b in zip(('girassol','ervilha','repetidora','batata','mina'),'GERBM'))
    config.ZUMBIS = tuple(Tipo(a,b,vida=100) for a,b in zip(('comum','blindado','rapido'),'zbr'))
    ambiente = types.ModuleType('pvz.ambiente')
    ambiente.ESPERAR=225
    ambiente.N_CELULAS=45
    ambiente.Ambiente=AmbienteFalso
    ambiente.decodificar_acao=lambda a:None if a==225 else (a//45,(a%45)//9,a%9)
    divisao=types.ModuleType('pvz.divisao')
    divisao.FASES_TREINO=(('calmo','misto','duas_ondas'),('calmo','uma_faixa_pesada','blindados'))
    divisao.FASES_TESTE=(('calmo','misto','blindados'),('cedo_apressado','misto','blindados'))
    divisao.VITRINE=((divisao.FASES_TESTE[0],20000),)
    divisao.SEMENTES_TREINO=range(0,10000)
    divisao.SEMENTES_TESTE=range(10000,20000)
    pvz=types.ModuleType('pvz')
    pvz.__path__=[]
    pvz.config=config
    modelo=types.ModuleType('desafio3.modelo')
    modelo.CNN1D = torch.nn.Identity
    modelo.mascara_da_entrada = lambda x: torch.ones((len(x),226),dtype=torch.bool)
    desafio=types.ModuleType('desafio3')
    desafio.__path__=[]
    for name,mod in [('pvz',pvz),('pvz.config',config),('pvz.ambiente',ambiente),
                     ('pvz.divisao',divisao),('desafio3',desafio),('desafio3.modelo',modelo)]:
        monkeypatch.setitem(sys.modules,name,mod)
    for name in ('visor.sessao','visor.__main__','visor.derrotas'):
        monkeypatch.delitem(sys.modules,name,raising=False)
    return importlib.import_module('visor.sessao')


class PoliticaFalsa:
    def __init__(self,modelo):self.modelo=modelo
    def __call__(self,x):
        m=x[:,20:].reshape(-1,225).bool()
        mascara=torch.cat([m,torch.ones((len(x),1),dtype=torch.bool)],1)
        logits=torch.full((len(x),226),-1e9)
        # Modelos diferentes: preferem plantar em células diferentes.
        favorito=0 if self.modelo=='s1' else 2
        logits[:,225]=1.0
        logits[:,favorito]=3.0
        logits[:,2]=2.9
        logits[~mascara]=-1e9
        return logits,torch.full((len(x),),0.23)


@pytest.fixture
def sessao(monkeypatch):
    mod=modulo_falso(monkeypatch)
    monkeypatch.setattr(mod,'carregar',lambda m: PoliticaFalsa(m))
    return mod.Sessao('s1')


def test_json_mascara_probabilidades(sessao):
    s=sessao.estado()
    assert len(s['mente']['probs'])==226
    assert abs(sum(s['mente']['probs'])-1)<1e-8
    assert all(prob==0 for prob,valid in zip(s['mente']['probs'],s['mente']['mascara']) if not valid)
    assert len(s['entrada'])==25 and len(s['entrada'][0])==5 and len(s['entrada'][0][0])==9
    assert len(s['mente']['top'])==5
    assert len(s['jogo']['plantas_info'])==5
    json.dumps(s,allow_nan=False)


def test_voltar_e_repetir(sessao):
    sessao.agir()
    antes=sessao.nos[1].amb.observar().copy()
    sessao.agir()
    acao_original=sessao.nos[1].acao
    depois=sessao.nos[2].amb.observar().copy()
    sessao.ir(1)
    sessao.agir(acao_original)
    assert sessao.i==2 and len(sessao.nos)==3
    np.testing.assert_array_equal(sessao.nos[1].amb.observar(),antes)
    np.testing.assert_array_equal(sessao.nos[2].amb.observar(),depois)


def test_alternativa_descarta_futuro(sessao):
    sessao.agir()
    sessao.agir()
    sessao.ir(0)
    sessao.agir(225)
    assert sessao.i==1 and len(sessao.nos)==2
    assert sessao.nos[0].forcada
    assert sessao.nos[0].acao==225


def test_contrafactual_igual_e_alternativa(sessao):
    x=sessao.contrafactual(sessao.atual.escolha)
    assert x['agente']==x['alternativa']
    y=sessao.contrafactual(225)
    assert y['agente']['decisoes']>0 and y['alternativa']['decisoes']>0
    assert sessao.i==0 and len(sessao.nos)==1  # não altera original


def test_comparacao_do_mesmo_modelo(sessao):
    sessao.comparar_com('s1')
    assert sessao.estado()['outro']['partida']['divergencia'] is None
    assert sessao.estado()['outro']['discorda']==[False]
    sessao.comparar_com(None)
    assert sessao.estado()['outro'] is None


def test_comparacao_diferente(sessao):
    sessao.comparar_com('s2')
    estado=sessao.estado()
    assert estado['outro']['modelo']=='s2'
    assert estado['outro']['partida']['divergencia']==0
    assert estado['outro']['discorda'][0]


def test_validacao(sessao):
    with pytest.raises(ValueError):sessao.ir(100)
    with pytest.raises(ValueError):sessao.agir(900)
    with pytest.raises(ValueError):sessao.contrafactual(-1)
    with pytest.raises(ValueError):sessao.nova(('cedo_apressado','misto','blindados'),123)
    for _ in range(6):sessao.agir()
    assert sessao.atual.amb.fim
    with pytest.raises(ValueError):sessao.agir()
    with pytest.raises(ValueError):sessao.contrafactual(225)


@pytest.mark.parametrize('semente', [-1, 10000])
def test_faixa_de_sementes_de_treino(sessao, semente):
    with pytest.raises(ValueError, match='sementes de treino'):
        sessao.nova(('calmo', 'misto', 'duas_ondas'), semente)
    assert sessao.i == 0


def test_rotulos_correspondem_as_coordenadas_da_tela(sessao):
    assert sessao.estado()['mente']['rotulo_escolha'] == 'girassol em faixa 1, coluna 1'


@pytest.mark.parametrize('semente', [10000, 20001])
def test_vitrine_preserva_semente_fixa(sessao, semente):
    with pytest.raises(ValueError, match='semente fixa'):
        sessao.nova(('calmo', 'misto', 'blindados'), semente)
    assert sessao.semente == 20000 and sessao.i == 0


@pytest.mark.parametrize('semente', [10000, 19999])
def test_teste_adicional_aceita_semente_editavel(sessao, semente):
    sessao.nova(('cedo_apressado', 'misto', 'blindados'), semente)
    sessao.agir()
    assert sessao.semente == semente and sessao.i == 1
    sessao.ir(0)
    assert sessao.atual.amb.tick == 0


@pytest.mark.parametrize('semente', [9999, 20000])
def test_teste_adicional_rejeita_faixa_incorreta(sessao, semente):
    with pytest.raises(ValueError, match='sementes de teste'):
        sessao.nova(('cedo_apressado', 'misto', 'blindados'), semente)
    assert sessao.semente == 20000 and sessao.i == 0


def _politica_oficial():
    """A classe original, sem importar infraestrutura de treino exclusiva do Windows."""
    import ast
    from desafio3.modelo import CNN1D, mascara_da_entrada

    caminho = Path('rl/ppo.py')
    modulo = ast.parse(caminho.read_text(encoding='utf-8'))
    classe = next(n for n in modulo.body if isinstance(n, ast.ClassDef) and n.name == 'Politica')
    namespace = {'nn': torch.nn, 'torch': torch, 'CNN1D': CNN1D,
                 'mascara_da_entrada': mascara_da_entrada}
    exec(compile(ast.Module(body=[classe], type_ignores=[]), str(caminho), 'exec'), namespace)
    return namespace['Politica']


def _validar_integracao_real():
    """Executado em processo separado para não herdar os dublês dos testes acima.

    Só uma fase de treino; não percorre a vitrine nem grava resultados.
    """
    import hashlib
    from visor.sessao import MODELOS, Sessao
    from visor.__main__ import handler_para
    from pvz.divisao import FASES_TESTE, FASES_TREINO, VITRINE

    torch.set_num_threads(1)
    protocolo = json.loads(Path('lab/generalizacao_final/execucao_20261027/protocolo.json').read_text(encoding='utf-8'))
    for agente in protocolo['agentes']:
        if agente.get('checkpoint'):
            assert hashlib.sha256(Path(agente['checkpoint']).read_bytes()).hexdigest() == agente['hash']
    hash_esperado = next(a['hash'] for a in protocolo['agentes'] if a['id'] == 'cnn1d-v2a-s1')
    assert hashlib.sha256(MODELOS['s1'].read_bytes()).hexdigest() == hash_esperado
    sessao = Sessao('s1')
    sessao.nova(FASES_TREINO[0], 42)
    referencia = _politica_oficial()().eval().requires_grad_(False)
    referencia.load_state_dict(sessao.pol.state_dict(), strict=True)
    pesos = {k: v.clone() for k, v in sessao.pol.state_dict().items()}
    for _ in range(3):
        x = torch.from_numpy(sessao.atual.amb.observar())[None]
        assert x.shape == (1, 25, 5, 9)
        with torch.no_grad():
            logits, valor = sessao.pol(x)
            log_ref, val_ref = referencia(x)
        assert logits.shape == (1, 226)
        assert torch.equal(logits, log_ref) and torch.equal(valor, val_ref)
        assert all(not p.requires_grad for p in sessao.pol.parameters())
        sessao.agir()
    sessao.nova(FASES_TREINO[0], 42)

    servidor = HTTPServer(('127.0.0.1', 0), handler_para(sessao))
    thread = threading.Thread(target=servidor.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{servidor.server_address[1]}'

    def req(path, dados=None):
        corpo = None if dados is None else json.dumps(dados).encode()
        with urlopen(Request(base + path, data=corpo, headers={'Content-Type': 'application/json'}), timeout=40) as r:
            assert r.status == 200
            return r.read().decode() if path == '/' else json.loads(r.read())

    try:
        assert 'Visor do agente' in req('/')
        fases = req('/api/opcoes')['fases']
        assert len(fases) == len({f['fase'] for f in fases}) == 27
        assert {tuple(f['fase'].split(',')) for f in fases} == set(FASES_TESTE) | set(FASES_TREINO)
        assert [(f['fase'], f['semente']) for f in fases if f['tipo'] == 'vitrine'] == [(','.join(f), s) for f, s in VITRINE]
        assert [f['rotulo'].split(':')[0] for f in fases if f['tipo'] == 'teste'] == ['Teste 4', 'Teste 5', 'Teste 6']
        assert [sum(f['grupo'] == g for f in fases) for g in ('Vitrine', 'Teste — outras combinações', 'Treinamento')] == [3, 3, 21]
        inicial = req('/api/estado')
        m = inicial['mente']
        assert inicial['modelo'] == 's1'
        assert len(m['probs']) == 226 and abs(sum(m['probs']) - 1) < 1e-10
        assert np.isfinite(m['probs']).all() and np.isfinite(m['v'])
        assert m['mascara'] == sessao.atual.amb.mascara().tolist()
        assert all(p == 0 for p, valida in zip(m['probs'], m['mascara']) if not valida)
        assert m['escolha'] == int(np.argmax(m['probs']))
        np.testing.assert_array_equal(inicial['entrada'], sessao.atual.amb.observar())
        passo = req('/api/agir', {})
        assert passo['i'] == 1 and passo['jogo']['tick'] == 20
        assert req('/api/ir', {'t': 0})['entrada'] == inicial['entrada']
        assert req('/api/ir', {'t': 1})['entrada'] == passo['entrada']
        req('/api/ir', {'t': 0})
        alternativa = next(i for i, valida in enumerate(m['mascara']) if valida and i != m['escolha'])
        forçada = req('/api/agir', {'acao': alternativa})
        assert forçada['n'] == 2 and forçada['linha'][0]['forcada']
        assert forçada['linha'][0]['acao'] == alternativa
        req('/api/ir', {'t': 0})
        antes_cf = req('/api/estado')
        cf = req('/api/contrafactual', {'acao': alternativa})
        assert cf['agente']['acao'] == m['escolha']
        assert cf['alternativa']['acao'] == alternativa
        assert all(r['decisoes'] > 0 and isinstance(r['venceu'], bool) for r in cf.values())
        assert req('/api/estado') == antes_cf
        outro = req('/api/comparar_com', {'modelo': 's2'})
        assert outro['outro']['modelo'] == 's2' and outro['outro']['partida']['decisoes'] > 0
        assert outro['entrada'] == inicial['entrada']
        assert req('/api/comparar_com', {'modelo': None})['outro'] is None
        assert req('/api/modelo', {'modelo': 's1'})['i'] == 0
        assert req('/api/nova', {'fase': ','.join(FASES_TREINO[0]), 'semente': 42})['i'] == 0
        assert req('/api/derrotas') == []
        with pytest.raises(HTTPError) as erro:
            req('/api/agir', {'acao': 999})
        assert erro.value.code == 400
        assert hashlib.sha256(MODELOS['s1'].read_bytes()).hexdigest() == hash_esperado
        assert all(torch.equal(v, sessao.pol.state_dict()[k]) for k, v in pesos.items())
        print('Integração real OK: s1, política oficial idêntica, HTTP, linha do tempo, ação forçada, contrafactual e s2; pesos preservados.')
    finally:
        servidor.shutdown()
        thread.join(timeout=5)
        servidor.server_close()


def test_integracao_com_pesos_reais():
    raiz = Path(__file__).resolve().parents[1]
    resultado = subprocess.run(
        [sys.executable, '-B', '-c', "import runpy; runpy.run_path('tests/test_visor.py')['_validar_integracao_real']()"],
        cwd=raiz, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=90,
    )
    assert resultado.returncode == 0, resultado.stdout + resultado.stderr


def _validar_fase_teste_real(indice):
    """Uma demonstração funcional por fase; não calcula taxa de vitória nem grava partidas."""
    from visor.sessao import MODELOS, Sessao
    from visor.__main__ import handler_para
    from pvz.divisao import FASES_TESTE, VITRINE

    torch.set_num_threads(1)
    fase = [f for f in FASES_TESTE if f not in {v for v, _ in VITRINE}][indice]
    # Todos os cinco checkpoints reais executam três decisões nessa combinação.
    for modelo in MODELOS:
        s = Sessao(modelo)
        s.nova(fase, 10100)
        for _ in range(3):
            e = s.estado()
            assert np.asarray(e['entrada']).shape == (25, 5, 9)
            assert len(e['mente']['probs']) == 226
            assert abs(sum(e['mente']['probs']) - 1) < 1e-10
            assert e['mente']['mascara'][e['mente']['escolha']]
            s.agir()
        assert s.i == 3 and s.atual.amb.tick == 60

    s = Sessao('s1')
    servidor = HTTPServer(('127.0.0.1', 0), handler_para(s))
    thread = threading.Thread(target=servidor.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{servidor.server_address[1]}'

    def req(rota, dados=None):
        corpo = None if dados is None else json.dumps(dados).encode()
        with urlopen(Request(base + rota, data=corpo, headers={'Content-Type': 'application/json'}), timeout=40) as r:
            assert r.status == 200
            return json.loads(r.read())

    try:
        inicial = req('/api/nova', {'fase': ','.join(fase), 'semente': 10100})
        for _ in range(3):
            ultimo = req('/api/agir', {})
        assert ultimo['i'] == 3 and ultimo['n'] == 4
        assert req('/api/ir', {'t': 0})['entrada'] == inicial['entrada']
        assert req('/api/ir', {'t': 3})['entrada'] == ultimo['entrada']
        req('/api/ir', {'t': 0})
        mente = inicial['mente']
        alternativa = next(a for a, v in enumerate(mente['mascara']) if v and a != mente['escolha'])
        forcada = req('/api/agir', {'acao': alternativa})
        assert forcada['n'] == 2 and forcada['linha'][0]['forcada']
        req('/api/ir', {'t': 0})
        antes = req('/api/estado')
        cf = req('/api/contrafactual', {'acao': alternativa})
        assert cf['agente']['acao'] == mente['escolha'] and cf['alternativa']['acao'] == alternativa
        assert all(isinstance(r['venceu'], bool) and r['decisoes'] > 0 for r in cf.values())
        assert req('/api/estado') == antes
        outro = req('/api/comparar_com', {'modelo': 's2'})
        assert outro['outro']['modelo'] == 's2' and outro['outro']['partida']['decisoes'] > 0
        assert outro['fase'] == list(fase) and outro['semente'] == 10100
        req('/api/comparar_com', {'modelo': None})
        assert req('/api/modelo', {'modelo': 's3'})['fase'] == list(fase)
        assert req('/api/nova', {'fase': ','.join(fase), 'semente': 10101})['semente'] == 10101
        with pytest.raises(HTTPError) as erro:
            req('/api/nova', {'fase': ','.join(fase), 'semente': 9999})
        assert erro.value.code == 400
        print('Fase adicional validada com pesos reais:', fase)
    finally:
        servidor.shutdown()
        thread.join(timeout=5)
        servidor.server_close()


@pytest.mark.parametrize('indice', [0, 1, 2], ids=['teste4', 'teste5', 'teste6'])
def test_fase_adicional_com_pesos_reais(indice):
    resultado = subprocess.run(
        [sys.executable, '-B', '-c', f"import runpy; runpy.run_path('tests/test_visor.py')['_validar_fase_teste_real']({indice})"],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
        encoding='utf-8', errors='replace', timeout=90,
    )
    assert resultado.returncode == 0, resultado.stdout + resultado.stderr


def test_http_rotas(sessao,monkeypatch):
    import visor.__main__ as app
    monkeypatch.setattr(app,'MODELOS',{'s1':None,'s2':None})
    servidor=HTTPServer(('127.0.0.1',0),app.handler_para(sessao))
    thread=threading.Thread(target=servidor.serve_forever,daemon=True)
    thread.start()
    base=f'http://127.0.0.1:{servidor.server_address[1]}'
    def req(path,dados=None):
        corpo=None if dados is None else json.dumps(dados).encode()
        request=Request(base+path,data=corpo,headers={'Content-Type':'application/json'})
        with urlopen(request,timeout=5) as response:
            if path=='/':return response.status,response.read().decode()
            return response.status,json.loads(response.read())
    try:
        status,html=req('/')
        assert status==200 and 'Visor do agente' in html and '25 canais' in html
        status,op=req('/api/opcoes')
        assert status==200 and len(op['fases'])==4
        assert req('/api/estado')[1]['i']==0
        assert req('/api/agir',{})[1]['i']==1
        assert req('/api/ir',{'t':0})[1]['i']==0
        assert req('/api/contrafactual',{'acao':225})[1]['alternativa']['acao']==225
        assert req('/api/comparar_com',{'modelo':'s2'})[1]['outro']['modelo']=='s2'
        assert req('/api/comparar_com',{'modelo':None})[1]['outro'] is None
        assert req('/api/modelo',{'modelo':'s1'})[1]['i']==0
        assert req('/api/nova',{'fase':'calmo,misto,blindados','semente':20000})[1]['i']==0
        assert req('/api/derrotas')[1]==[]
        with pytest.raises(HTTPError) as err:req('/api/ir',{'t':999})
        assert err.value.code==400
    finally:
        servidor.shutdown()
        thread.join(timeout=3)
        servidor.server_close()
