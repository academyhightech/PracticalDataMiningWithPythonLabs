from dataclasses import dataclass

# Keeps the project's business goal in one place.
# Type hints help catch misuse early.
# Values: campaign cost 35 TL, value of a retained customer 180 TL.
@dataclass
class ProjectGoal:
    target_metric: str
    campaign_cost: float
    retained_customer_value: float

target = ProjectGoal("PR-AUC", 35.0, 180.0)
print(f"Metric: {target.target_metric}")
print(f"Net value: {target.retained_customer_value - target.campaign_cost:.0f} TL")
