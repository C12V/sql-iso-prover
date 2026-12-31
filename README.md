# sql-iso-prover

[![CI](https://github.com/C12V/sql-iso-prover/actions/workflows/ci.yml/badge.svg)](https://github.com/C12V/sql-iso-prover/actions/workflows/ci.yml)

Analisador estático em Python 3.13 (apenas stdlib) para detecção de anomalias de isolamento transacional via Dependency Serialization Graph (DSG). Le arquivos `.sql` ou modulos `.py`, elimina falsos positivos com poda semantica em quatro camadas, resolve restrições lineares de diferença via Bellman-Ford, sintetiza contra-exemplos de intercalacao, reproduz falhas concorrentemente com `threading.Barrier` e calcula o menor conjunto de correcoes por custo total (Minimum Hitting Set).

## Recursos

- **Lexer e parser SQL recursivo-descendente**: suporta `CREATE TABLE` (PK, `UNIQUE`, `FK`), `BEGIN [DEFERRED|IMMEDIATE|EXCLUSIVE]` / `COMMIT`, `WITH [RECURSIVE]` CTEs (incluindo writable CTEs `DELETE/UPDATE/INSERT ... RETURNING`), `SELECT ... JOIN ... WHERE ... FOR UPDATE|SHARE|KEY SHARE`, `NOT (...)` via leis de De Morgan para DNF, subqueries em `EXISTS`, `NOT EXISTS`, `IN (SELECT ...)` e `FROM (SELECT ...)`, `INSERT ... ON CONFLICT`, `UPDATE`, `DELETE` e marcadores `-- @tx <nome>`. Triggers, funções e clausulas `OVER` emitem aviso `UNSUPPORTED_CONSTRUCT`.
- **Extrator Python AST**: inspeciona chamadas `cursor.execute(...)` em blocos transacionais e acompanha o fluxo `fetchone()`/`fetchall()` até `UPDATE` para diferenciar Read-Modify-Write de escritas independentes.
- **Poda semantica e aritmetica de diferenças**:
  1. Intersecao por coluna lida/escrita (não por tabela inteira).
  2. Prova de predicados disjuntos (`=`, `!=`, `<`, `<=`, `>`, `>=`, `IN`, `IS NULL`), migracao de linha via `UPDATE` (pre-image e post-image) e solver de logica de diferenças (`x - y <= c`) por Bellman-Ford em `int`/`real` (com peso infinitesimal para desigualdades estritas).
  3. Aliasing estrito de PK/`UNIQUE` (`MUST_SAME`, `MAY_ALIAS`, `MUST_DIFF`): apenas literais identicos ou o mesmo parâmetro nomeado dentro da mesma transação disparam First-Committer-Wins sob `SNAPSHOT ISOLATION`. Parâmetros distintos (`:from_id` vs `:to_id`, `?` vs `?`) nunca suprimem Write Skew.
  4. Escopo exato de travas: `optimistic_lock` (`WHERE version = :v`) e `UPDATE` atomico (`col = col - :x`) neutralizam apenas Lost Update (`P4`) na própria transação; `SELECT ... FOR UPDATE` poda `rw-item` somente quando a existencia da linha e garantida (lookup único), mantendo range/agregado como `rw-pred` no PostgreSQL e podando phantoms via gap locks no `mysql-innodb`.
- **Perfis de SGBD (`--engine`)**:
  - `postgres`: `REPEATABLE READ` como Snapshot Isolation com First-Committer-Wins e sem gap locks em `FOR UPDATE`.
  - `mysql-innodb`: leituras consistentes MVCC em `SELECT` simples com gap/next-key locks em `SELECT ... FOR UPDATE`.
  - `sqlite-wal`: `BEGIN IMMEDIATE`/`EXCLUSIVE` serializa escritas eliminando Lost Update e Write Skew; `BEGIN DEFERRED` continua sujeito a anomalias read-then-write.
- **DSG e detecção completa de deadlocks**: arestas `ww`, `wr`, `rw-item`, `rw-pred` e grafo de transicoes de lock sobre `(tabela, chave)` com Tarjan SCC + algoritmo de Johnson detectando ciclos de 2, 3, ..., N transações e self-deadlock por ordem não-canônica de locks parametrizados na mesma tabela.
- **Minimum Pivot Fix e reprodução dinâmica**: branch-and-bound otimizando `(total_cost, len(chosen))` para priorizar correcoes cirurgicas baratas sobre `SERIALIZABLE` global. Com `--emit-repro` e `--verify-dynamic`, gera e executa script Python com `sqlite3` e `threading.Barrier` reproduzindo a intercalacao exata do contra-exemplo.

## Execução

```bash
python3 -m sql_iso_prover.cli examples/oncall_doctors.sql --isolation SI --engine postgres
python3 -m sql_iso_prover.cli examples/oncall_doctors.sql --engine mysql-innodb --format json
python3 -m sql_iso_prover.cli examples/oncall_doctors.sql --format dot
python3 -m sql_iso_prover.cli examples/oncall_doctors.sql --emit-repro repro.py --verify-dynamic
python3 -m sql_iso_prover.cli app.py --engine sqlite-wal --compare-levels
```

## Testes

```bash
python3 -m unittest discover -s tests -v
```

## Licença

Apache License 2.0 — Copyright (c) 2026 Carlos (C12V). Consulte [LICENSE](LICENSE) e [NOTICE](NOTICE).
