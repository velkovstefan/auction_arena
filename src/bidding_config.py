CATEGORIES = [
    'widget', 'household', 'tool', 'decor', 'gadget',
    'appliance', 'collectible', 'instrument', 'electronics', 'equipment',
]
CATEGORY_IDX = {c: i for i, c in enumerate(CATEGORIES)}

ACTION_WITHDRAW = 0
ACTION_RAISE_MIN = 1
ACTION_RAISE_MID = 2
ACTION_RAISE_BIG = 3
ACTIONS = [ACTION_WITHDRAW, ACTION_RAISE_MIN, ACTION_RAISE_MID, ACTION_RAISE_BIG]
NUM_ACTIONS = len(ACTIONS)

# markup as a fraction of the item's starting price.
# RAISE_MIN is None because it comes from each agent's min_markup_pct.
ACTION_MARKUP = {
    ACTION_RAISE_MIN: None,
    ACTION_RAISE_MID: 0.25,
    ACTION_RAISE_BIG: 0.5,
}


def action_to_bid(action, item, highest_bid, budget, min_markup_pct):
    """Turn an action into (final_action, bid_price). Shared by all learning bidders."""
    if action == ACTION_WITHDRAW:
        return ACTION_WITHDRAW, -1

    markup = min_markup_pct if action == ACTION_RAISE_MIN else ACTION_MARKUP[action]
    if highest_bid > 0:
        bid_price = int(highest_bid + item.price * markup)
    else:
        bid_price = int(item.price)

    if bid_price > budget:
        return ACTION_WITHDRAW, -1
    return action, bid_price