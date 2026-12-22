WITH "__duckdb_s0" AS NOT MATERIALIZED (
SELECT attack_cat, COUNT(*) AS flows, AVG(sbytes) AS mean_sbytes
 FROM "train" WHERE (label = 1
) GROUP BY attack_cat

)
SELECT * FROM "__duckdb_s0" AS "train" ORDER BY flows DESC

