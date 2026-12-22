SELECT attack_cat AS class,
    COUNT(*) AS n,
    quantile_cont(dur, 0.5) AS dur,
    quantile_cont(spkts, 0.5) AS spkts,
    quantile_cont(dpkts, 0.5) AS dpkts,
    quantile_cont(sbytes, 0.5) AS sbytes,
    quantile_cont(dbytes, 0.5) AS dbytes,
    quantile_cont(rate, 0.5) AS rate,
    quantile_cont(sttl, 0.5) AS sttl,
    quantile_cont(dttl, 0.5) AS dttl,
    quantile_cont(smean, 0.5) AS smean,
    quantile_cont(dmean, 0.5) AS dmean,
    quantile_cont(ct_state_ttl, 0.5) AS ct_state_ttl,
    quantile_cont(ct_srv_src, 0.5) AS ct_srv_src
FROM train
GROUP BY attack_cat
ORDER BY n DESC
