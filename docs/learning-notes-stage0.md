# Learning notes — Stage 0

Short explanations of the ideas the Stage 0 code uses. Read before touching `classical.py` or `oracle.py`.

## 1. The Gymnasium loop (10 minutes)

```python
obs, info = env.reset(seed=42)      # start an episode; the seed fixes the randomness
for t in range(30):
    action = policy.act(obs, t)      # 3 order quantities
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated: break
```

`terminated` = the task ended naturally; `truncated` = the time limit hit. Here episodes always end by
truncation at 30 periods. Source: Gymnasium docs, "Basic usage".

## 2. Inventory position

What you *will* have once everything on the way arrives, minus what you owe:

    position = on-hand + in-transit − backlog

Ordering decisions are made on position, not on-hand stock, otherwise you double-order while goods are
still travelling. (Snyder & Shen, *Fundamentals of Supply Chain Theory*, ch. 4.)

## 3. Base-stock (newsvendor) rule

Every period, order enough to bring position back to a target level S:

    S = mean demand over (lead time + 1) periods + z(CR) × std of that demand
    CR = b / (b + h)      # stock-out cost vs holding cost

z(CR) is the normal-distribution quantile. With b = 0.1 and h = 0.03 at the retailer, CR = 0.77 → z ≈ 0.74.
Intuition: the more a stock-out costs relative to holding a unit, the more safety stock you carry.

## 4. (s,S) rule

Same safety-stock idea, but you only order when position falls below a trigger s, and then you order back
up to S = s + EOQ. EOQ = √(2 × demand × fixed order cost / holding cost) is the batch size that balances
ordering and holding costs. Serial-v0 has no fixed order cost, so the paper uses a small virtual one to keep
the rule from collapsing into base-stock. (Snyder & Shen ch. 3–4.)

## 5. Why the oracle is a linear programme

Once the demand path is known, "how much to ship when" is a flow problem: stock balance per node per period
is linear, costs are linear in flows and stocks, and the objective (profit) is linear. The CBC solver finds
the exact optimum in well under a second. It is a ceiling, not a policy: no real planner knows future demand.

## 6. Blind vs informed

* **Blind**: the rule estimates demand from the last 5 periods it has actually seen. This is what a real
  planner has, and what an RL policy has, so it is the fair baseline.
* **Informed**: the rule is handed the true expected demand for every future period. It shows how much of a
  rule's loss is "didn't know the demand" versus "the rule itself is limited".

## 7. Observation of the day

The paper's base-stock heuristic computes the factory's target from a lead time of 0, so the factory holds
almost nothing and the whole chain under-supplies. Over 30 periods this costs ~24% of oracle; over 100 periods
the backlog compounds and the rule earns 14% of oracle. (s,S) keeps a buffer and stays at ~92%. Lesson for
Stage 3: a hybrid agent should be built on the stronger rule.
