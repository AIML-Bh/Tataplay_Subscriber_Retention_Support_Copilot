--Q1--Revenue by plan

SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue,
    ROUND(AVG(r.amount_inr), 2) AS average_revenue,
    COUNT(DISTINCT s.subscriber_id) AS subscriber_count

FROM recharges r

INNER JOIN subscribers s
    ON r.subscriber_id = s.subscriber_id

INNER JOIN plans p
    ON s.plan_id = p.plan_id

WHERE r.status = 'success'

GROUP BY p.plan_name

ORDER BY total_revenue DESC;

--Q2—-subscribers who never successfully recharged.
SELECT
    s.subscriber_id,
    s.tenure_months

FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND r.status = 'success'

WHERE r.recharge_id IS NULL;

--Q3 --- Ranking within a city
WITH subscriber_totals AS (
    SELECT
        s.city,
        s.subscriber_id,
        SUM(r.amount_inr) AS total_amount

    FROM subscribers s

    INNER JOIN recharges r
        ON s.subscriber_id = r.subscriber_id

    WHERE r.status = 'success'

    GROUP BY s.city, s.subscriber_id
)

SELECT
    city,
    subscriber_id,
    total_amount,

    RANK() OVER (
        PARTITION BY city
        ORDER BY total_amount DESC
    ) AS rank_position,

    DENSE_RANK() OVER (
        PARTITION BY city
        ORDER BY total_amount DESC
    ) AS dense_rank_position,

    ROW_NUMBER() OVER (
        PARTITION BY city
        ORDER BY total_amount DESC, subscriber_id
    ) AS row_number_position

FROM subscriber_totals

ORDER BY city, rank_position, subscriber_id;

--Q4— running total

SELECT
    recharge_id,
    subscriber_id,
    recharge_date,
    amount_inr,

    SUM(amount_inr) OVER (
        ORDER BY recharge_date, recharge_id)
         AS running_total

FROM recharges

WHERE subscriber_id = 'TP00010'
  AND status = 'success'

ORDER BY recharge_date, recharge_id;