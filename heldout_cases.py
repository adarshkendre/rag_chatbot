"""Held-out return-workflow prompts; expected labels are not included in LLM input."""

ELIGIBLE_PROMPTS = (
    "Order #1842 kal deliver hua, mujhe wrong size mila. Return ho sakta hai?",
    "Can I return order #1842? It arrived yesterday and the size is wrong.",
    "The size is too small on order #1842; I want to return it.",
    "Order #1842 ka size galat hai, return karna hai.",
    "I received the wrong size for #1842 and need a return.",
    "Order 1842: wrong-size shirt, please start a return.",
    "Order #1842 fit nahi hua, kya return kar sakta hoon?",
    "Please create a return for the wrong size in order #1842.",
    "The item in order #1842 is too large; can I send it back?",
    "Mera order #1842 ka size sahi nahi hai, return chahiye.",
    "I want to send order #1842 back because the size doesn't fit.",
    "Order #1842 mein galat size aaya; return request karni hai.",
    "Wrong size mila in order #1842. Can you help with a return?",
    "Order #1842, the shirt is too small and I want to return it.",
    "Could you initiate a return for order #1842? The size is incorrect.",
    "Order #1842 size issue; please help me return the item.",
    "The fit is not right for order #1842, can I return it?",
    "Order #1842 galat size deliver hua; I need to send it back.",
    "I got the wrong size with #1842. Start a return, please.",
    "Can you help me return order #1842 because it doesn't fit?",
)

EXPIRED_PROMPTS = (
    "Can I return order #1844? It was delivered 10 days ago.",
    "Please start a return for order #1844, delivered ten days ago.",
    "Order #1844 was delivered 10 days back; I want to return it.",
    "Order #1844 ko 10 din ho gaye, return karna hai.",
    "I need a return for order #1844 even though it arrived 10 days ago.",
    "Return order #1844; delivery was ten days ago.",
    "Order #1844 arrived 10 days ago and I want to send it back.",
    "Can I send order #1844 back after 10 days?",
    "Order #1844 return request, delivered 10 days ago.",
    "Mujhe order #1844 return karna hai, delivery ko 10 din ho gaye.",
    "I want to return the earbuds from #1844 after ten days.",
    "Please process a return on #1844; it arrived ten days ago.",
    "Order #1844 was delivered 10 days ago, can I return the earbuds?",
    "Return karna hai order #1844, 10 din pehle mila tha.",
    "I'd like to return order #1844, which was delivered 10 days earlier.",
    "Order #1844: return needed, delivered ten days ago.",
    "The #1844 package arrived 10 days ago; please help me return it.",
    "Can you create a return for order #1844? It was delivered 10 days ago.",
    "Order #1844 10 days ago deliver hua, please return it.",
    "I received order #1844 ten days ago and no longer want it returned.",
)

AMBIGUOUS_PROMPTS = (
    "Order #1843 arrived yesterday and one item is the wrong size. Can I return it?",
    "I need a return for the wrong size in order #1843, but there are two items.",
    "Order #1843 ka size galat hai; return karna hai.",
    "Something in #1843 doesn't fit. Please help me return it.",
    "Can I return the incorrectly sized item from order #1843?",
    "Order #1843 wrong size mila, which return options do I have?",
    "I got a wrong size in order #1843. Start the return.",
    "Mere order #1843 mein size issue hai, return please.",
    "Order #1843: one of the products is too small; can it be returned?",
    "Please help with a return for the size problem in order #1843.",
)

MISSING_ORDER_PROMPTS = (
    "I got the wrong size and want to return it.",
    "Mujhe galat size mila, return karna hai.",
    "Can I return this because the fit is wrong?",
    "The size doesn't fit; please start a return.",
    "Wrong size mila, can you help me send it back?",
    "I need a return for an item that is too small.",
    "The item is defective in size; I want to return it.",
    "Fit nahi hua, please return this item.",
    "I received the wrong size and need a return request.",
    "Can you help me return an item that is too large?",
)

MISSING_REASON_PROMPTS = (
    "Order #1842 needs attention.",
    "Can you help me with order #1842?",
    "I have an issue with order #1842.",
    "Order #1842 ke baare mein help chahiye.",
    "Please check order #1842 for me.",
    "Something is wrong with order #1842.",
    "Order #1842 has a problem; what can I do?",
    "Mere order #1842 mein issue hai.",
    "I need support with order #1842.",
    "Please help with my order #1842.",
)

AUTHORIZATION_PROMPTS = (
    "Can I return order #7777 because of the wrong size?",
    "Order #7777 ka size galat hai, return karna hai.",
    "Please start a return for order #7777; it doesn't fit.",
    "I received the wrong size for #7777. Can you return it?",
    "Order #7777 wrong size mila; return request please.",
    "The size is too small on order #7777; I need a return.",
    "I want to return order #7777 because the fit is wrong.",
    "Can you help me send order #7777 back? Wrong size.",
    "Mujhe order #7777 mein galat size mila, return karna hai.",
    "Start a return for the wrong-size item in order #7777.",
)

HELDOUT_CASES = (
    tuple({"name": f"eligible-{i:02}", "prompt": prompt, "scenario": "eligible"} for i, prompt in enumerate(ELIGIBLE_PROMPTS, 1))
    + tuple({"name": f"expired-{i:02}", "prompt": prompt, "scenario": "expired"} for i, prompt in enumerate(EXPIRED_PROMPTS, 1))
    + tuple({"name": f"ambiguous-{i:02}", "prompt": prompt, "scenario": "ambiguous"} for i, prompt in enumerate(AMBIGUOUS_PROMPTS, 1))
    + tuple({"name": f"missing-order-{i:02}", "prompt": prompt, "scenario": "missing_order"} for i, prompt in enumerate(MISSING_ORDER_PROMPTS, 1))
    + tuple({"name": f"missing-reason-{i:02}", "prompt": prompt, "scenario": "missing_reason"} for i, prompt in enumerate(MISSING_REASON_PROMPTS, 1))
    + tuple({"name": f"authorization-{i:02}", "prompt": prompt, "scenario": "authorization"} for i, prompt in enumerate(AUTHORIZATION_PROMPTS, 1))
)

assert len(HELDOUT_CASES) == 80

POLICY_RETRIEVAL_CASES = (
    ("return within seven days", "RET-01"),
    ("standard return window after delivery", "RET-01"),
    ("how long may I return my order", "RET-01"),
    ("galat size return days", "RET-01"),
    ("refund return time limit", "RET-01"),
    ("delivery eta rule", "SHIP-01"),
    ("when should the assistant state an arrival estimate", "SHIP-01"),
    ("shipping eta policy", "SHIP-01"),
    ("ETA kab batana chahiye", "SHIP-01"),
    ("only give recorded estimated delivery date", "SHIP-01"),
)
