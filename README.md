# sql-iso-prover

Analisador estatico em Python 3.13 (apenas stdlib) para deteccao de anomalias de isolamento transacional via Dependency Serialization Graph (DSG). Le arquivos `.sql` ou modulos `.py`, elimina falsos positivos com quatro camadas de poda semantica, sintetiza contra-exemplos de intercalacao e calcula o menor conjunto de correcoes (Minimum Hitting Set).

## Recursos

- **Lexer e parser SQL recursivo-descendente**: suporta `CREATE TABLE` (PK, `UNIQUE`, `FK`), `BEGIN`/`COMMIT`, `SELECT ... JOIN ... WHERE ... FOR UPDATE|SHARE|KEY SHARE`, `INSERT ... ON CONFLICT`, `UPDATE`, `DELETE` e marcadores `-- @tx <nome>`. Estruturas nao modeladas (CTEs, triggers, funcoes de janela) emitem aviso `UNSUPPORTED_CONSTRUCT`.
- **Extrator Python AST**: inspeciona chamadas `cursor.execute(...)` em blocos transacionais e acompanha o fluxo `fetchone()`/`fetchall()` ate `UPDATE` para diferenciar Read-Modify-Write de escritas independentes.
- **Poda de falsos positivos em 4 camadas**:
  1. Intersecao por coluna lida/escrita (nao por tabela inteira).
  2. Prova de predicados disjuntos (`=`, `!=`, `<`, `<=`, `>`, `>=`, `IN`, `IS NULL`).
  3. Consciencia de PK/`UNIQUE` para distinguir First-Committer-Wins sob `SNAPSHOT ISOLATION` de Write Skew.
  4. Reconhecimento de `FOR UPDATE`, `UPDATE` atomico (`col = col + 1`) e optimistic locking (`WHERE version = :v`).
- **DSG e ciclos elementares**: arestas tipadas `ww`, `wr`, `rw-item`, `rw-pred` e `lock-order`; enumera ciclos via Tarjan SCC + algoritmo de Johnson classificando Lost Update (`P4`), Write Skew (`G2-item`), Phantom Write Skew (`G2-pred`), Read Skew (`G-single`) e Lock-Order Deadlock sob `READ COMMITTED`, `SNAPSHOT ISOLATION` e `SERIALIZABLE`.
- **Contra-exemplo e Minimum Pivot Fix**: gera intercalacao exata (ex. `T1:R -> T2:R -> T1:W -> T1:C -> T2:W -> T2:C`) e resolve o Minimum Hitting Set via branch-and-bound. Exporta texto, JSON e Graphviz DOT.

## Execucao

```bash
python3 -m sql_iso_prover.cli examples/oncall_doctors.sql --isolation SI
python3 -m sql_iso_prover.cli examples/oncall_doctors.sql --format json
python3 -m sql_iso_prover.cli examples/oncall_doctors.sql --format dot
python3 -m sql_iso_prover.cli app.py --compare-levels
```

## Testes

```bash
python3 -m unittest discover -s tests -v
```

## Licenca

MIT - 2026 Carlos.
