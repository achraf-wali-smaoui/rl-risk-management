from risk_control import train, rollout

policy = train()
print("learned values", policy)
print("independent-seed synthetic reward and steps", rollout(policy))
