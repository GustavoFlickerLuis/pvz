# Visor interativo PvZ — CNN1D PPO v2a

Visor local para inspecionar os cinco modelos treinados, sem treinar a rede ou alterar o simulador. Usa os pesos reais em `rl/logs/lab-f1-v2a-s{1,2,3,4,6}/modelo.pt`, incluídos nesta branch. Inferência CPU, observação **25 × 5 × 9**, **226 ações**, máscara, k=20 e escolha determinística por argmax.

## Instalação e execução

Na primeira instalação, em PowerShell no Windows (validado com Python 3.11):

```powershell
git clone --branch visor-reconstrucao --single-branch https://github.com/GustavoFlickerLuis/pvz.git pvz-visor
cd pvz-visor
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m visor --modelo s1 --porta 8000
```

O repositório requer acesso à conta autorizada no GitHub. O requirements histórico instala PyTorch com suporte a CUDA, mas o visor executa inferência em CPU. Não é necessário iniciar treino, fila, monitor ou avaliação.

Com o ambiente Python já ativado, execute na raiz do checkout:

```console
python -m visor --modelo s1 --porta 8000
```

Abra **http://localhost:8000**. O servidor atende somente em `127.0.0.1`; encerre com `Ctrl+C` no terminal. Uma thread de inferência é o padrão (`--threads N` permite ajustar). Não há CDN, JavaScript externo ou serviço adicional. O caminho e o SHA-256 do checkpoint carregado aparecem no terminal; falhas de carregamento não substituem a rede por um modelo fictício.

Modelos disponíveis: **s1, s2, s3, s4 e s6**. Escolha com `--modelo` ou pelo seletor **modelo**. Trocar o modelo reinicia a partida atual. **Comparar com** mantém a rede principal e acrescenta as escolhas de outra rede e o resultado dela jogando a mesma fase/semente desde o início.

## As 27 combinações de fases

O menu deriva diretamente de `FASES_TESTE`, `FASES_TREINO` e `VITRINE` em `pvz.divisao`. Esse módulo e a divisão original não foram alterados. Há três grupos sem repetir combinações:

| Grupo | Quantidade | Semente |
|---|---:|---|
| Vitrine | 3 | Fixas: 20000, 20001 e 20002 |
| Teste — outras combinações | 3 | Editável: 10000–19999, padrão 10000 |
| Treinamento | 21 | Editável: 0–9999, padrão 0 |

As três combinações adicionais são **Teste 4** (`calmo,rapidos_em_massa,duas_ondas`), **Teste 5** (`cedo_apressado,misto,blindados`) e **Teste 6** (`so_rapidos,uma_faixa_pesada,tudo_junto`). As outras três combinações de `FASES_TESTE` já aparecem em Vitrine.

As seis fases de teste **não foram utilizadas no treinamento da política PPO**, mas **já foram avaliadas no experimento final de generalização de 27/10/2026**, com sementes 10100–10149. O visor demonstra essas combinações depois da abertura do teste; não representa um novo teste intocado e não registra resultados científicos.

Selecione a fase, ajuste a semente quando habilitada e clique em **Nova partida**. As vitrines preservam suas sementes fixas tanto na tela quanto na API.

## Recursos da interface

- Gramado, plantas/zumbis presentes, vida, sol e progresso, sem mostrar spawns futuros.
- Probabilidades mascaradas, mapa de calor, cinco ações mais prováveis, valor V(s) e os 25 canais de entrada.
- Avançar, voltar, início, cursor e gráfico da linha do tempo. Avançar por decisões registradas preserva o futuro existente.
- Selecionar uma planta e célula (ou Esperar) marca uma ação; **Forçar** aplica a ação válida e cria outro futuro daquele ponto. Coordenadas exibidas começam em 1.
- **Comparar até o fim** pausa Auto e simula a escolha da rede e a alternativa em clones; mostra os desfechos sem modificar a partida principal.
- Comparação entre modelos e reprodução automática, iniciada somente pelo usuário.

Atalhos fora dos campos de formulário: `←` volta, `→` avança, `espaço` alterna Auto, `F` força e `C` compara. A sessão é compartilhada pelas abas conectadas ao mesmo servidor; reiniciar o processo perde a linha do tempo mantida em memória. Inferência CPU não deve ser apresentada como reprodução bit a bit do experimento histórico CUDA.

## Testes

```console
python -m pytest tests/test_visor.py -q
```

São **21 testes**: contrato com dublês, limites de sementes, sementes fixas da vitrine, catálogo completo sem duplicações e integração em subprocessos com pesos reais. Conferem os cinco hashes contra o protocolo, carregamento estrito e igualdade de logits/V com a classe `Politica` extraída do código original de `rl/ppo.py`, sem importar a infraestrutura de treino do Windows.

Cada fase adicional executa três decisões com cada um dos cinco checkpoints. Há também testes de API, histórico, jogada forçada, contrafactual e comparação com s2 nas novas fases. São verificações funcionais pontuais, sem treinamento, varredura de sementes, cálculo de taxa de vitória ou gravação de resultados históricos. As três vitrines não são percorridas automaticamente.

## Exemplos opcionais de derrotas

O seletor funciona quando existem exemplos locais. Este gerador opcional joga somente fases de treinamento e pode demorar; não é executado pelo servidor nem pela suíte de testes:

```console
python -m visor.derrotas --modelo s1 --sementes 0:30
```

A saída `visor/derrotas/` é ignorada pelo Git e não integra a publicação. Pesos, arquitetura, regras, divisão e resultados de generalização permanecem preservados. A continuidade do visor está em `visor/AGENTS.md`; o AGENTS.md da raiz é evidência histórica congelada.
