"""The categories the classifier predicts.

Outflows only. `other` and `one_off` are left out because they depend on
whether a payment repeats, which the description alone cannot show. Every
name here is a value of the `category` enum in
schemas/classification.schema.json, so a prediction can be handed to the
assessor unchanged.
"""

LIVING = (
    "transport",
    "utilities",
    "insurance",
    "food_grocery_clothing_personal_care",
    "recreation_entertainment",
    "monthly_subscriptions",
    "education",
    "childcare_child_support",
    "rent_board_paid",
    "medical",
    "extracurricular",
)

# Outflows that are not living expenses. Mislabelling one of these as a
# living expense inflates the figure the lender relies on, and the reverse
# hides real spending.
SAVINGS_GIVING = ("kiwisaver_savings_investments", "donations_tithings")
NOT_LIVING = (
    "internal_transfer",
    "credit_card_repayment",
    "loan_repayment",
    "mortgage_repayment",
)

CATEGORIES = LIVING + SAVINGS_GIVING + NOT_LIVING
INDEX = {name: i for i, name in enumerate(CATEGORIES)}
