# Continuidade — visor PvZ — 27/11/2026

## Escopo e autorização atuais

O usuário aprovou finalizar o visor e publicar por commit/push **somente em `visor-reconstrucao`**, repositório `GustavoFlickerLuis/pvz`. Essa autorização substitui a proibição de publicação da primeira etapa de teste manual. Não fazer merge nem alterar `main` ou `lab-v2a-generalizacao`. Não treinar, alterar pesos/arquitetura/regras/divisão ou reescrever resultados históricos.

A branch parte de `f078adb`, que já contém o laboratório e os cinco checkpoints finais. O AGENTS.md da raiz é uma evidência histórica congelada; não editá-lo. A continuidade específica do visor fica neste arquivo, fora dos hashes do protocolo.

## Implementação

- Fontes importados do ZIP `visor_pvz_reconstruido.zip`: `__init__.py`, `sessao.py`, `__main__.py`, `index.html`, `derrotas.py`, testes e README. Preservadas as melhorias da primeira integração.
- Catálogo único derivado de `pvz.divisao`, usado pela API e pela validação de sessões: 3 vitrines fixas, 3 testes adicionais e 21 fases de treinamento, total de 27 combinações únicas. O frontend usa grupos HTML e metadados explícitos das sementes.
- Vitrine: 20000/20001/20002, sem edição. Testes 4/5/6: 10000–19999, padrão 10000. Treinamento: 0–9999, padrão 0. As faixas vêm de `SEMENTES_TESTE` e `SEMENTES_TREINO`; nenhuma mudança em `pvz/divisao.py`.
- As seis combinações de teste não treinaram a política PPO, mas já participaram da avaliação final de **27/10/2026**, sementes 10100–10149. Demonstrações do visor são posteriores à abertura, não teste intocado nem nova avaliação científica.
- Inferência CPU, carregamento estrito dos pesos reais, parâmetros sem gradientes, uma thread por padrão, k=20, formato v2 (25,5,9), 226 logits mascarados e probabilidades. A leitura da CNN1D é idêntica à `Politica` oficial; fontes e pesos históricos permanecem intactos.
- Avançar sobre nós existentes preserva o histórico; forçar uma ação cria outro futuro. Contrafactual pausa Auto, joga dois clones e preserva a sessão principal. Comparação entre modelos, controles durante requisições, cursor, coordenadas começando em 1 e tensor sem arredondamento foram mantidos.
- Ícone SVG embutido elimina a requisição inexistente de favicon. Erros de arquivo/runtime são retornados em JSON e registrados no terminal, sem fallback para modelo fictício.
- `visor/derrotas/` é saída opcional local ignorada pelo Git. O gerador não roda automaticamente e não foi executado nesta publicação.

## Validação antes da publicação

- Primeira integração: oito testes do ZIP e depois 12 testes com integração real passaram.
- Versão completa: **21 testes passaram em 17,01 s** com `python -B -m pytest tests/test_visor.py -q -p no:cacheprovider`.
- Testes reais em subprocessos isolam os dublês. Conferem hashes dos cinco modelos no protocolo, logits/V idênticos à classe original de `rl/ppo.py` (extraída sem importar infraestrutura de treino), máscara, normalização, limites de sementes e catálogo sem duplicações.
- Em cada fase adicional: três decisões com cada um dos cinco modelos; API real com s1 valida histórico, ação forçada, contrafactual, comparação com s2 e troca de modelo/semente. São verificações pontuais, sem estatísticas de desempenho nem gravação de partidas.
- Edge: grupos 3/3/21, sementes editáveis das novas fases, três decisões (60 ticks) em cada nova combinação com s1 e semente 10123; navegação preservada, jogada forçada e pausa de Auto no contrafactual. Conferência final sem erros no console/JavaScript ou nas rotas. O visor foi deixado em s1, vitrine 1, decisão 0 e Auto desligado.
- Corrigidas durante a validação: leitura do checkpoint vazio dos baselines na checagem de hashes e 404 do favicon. As verificações correspondentes passaram depois das correções.
- Hashes de **1.205 arquivos preexistentes** conferidos antes/depois sem divergências, incluindo os pesos, simulador, arquitetura, divisão e resultados históricos. Os cinco checkpoints coincidem com o protocolo. Não há treino, varredura de sementes nem nova avaliação científica.
- Resultados de execução, logs, screenshots e helpers permanecem fora da worktree, na pasta local de trabalho; não fazem parte do commit. A suíte completa do projeto não foi rodada porque contém treinamentos e avaliações fora do escopo.

## Operação e próximos passos

Instruções portáveis de instalação, modelos, fases, recursos e testes em `README_VISOR.md`. Com dependências instaladas, a partir da raiz: `python -m visor --modelo s1 --porta 8000`, depois `http://localhost:8000`.

O servidor mantém uma sessão em memória compartilhada entre abas. Reiniciar descarta esse histórico. CPU é validação funcional, sem promessa de reprodução bit a bit do experimento CUDA.

Após revisão do diff e publicação autorizada, reabrir o navegador para o teste manual do usuário e preservar o servidor. A comprovação do push e o hash final devem ser conferidos pelo Git; os detalhes locais de processo e execução ficam no AGENTS.md do checkout principal.
