"""
ShopMate AI — E-commerce Knowledge Base
-----------------------------------------
A small, hand-curated set of (intent, sample questions, answer) records
covering common e-commerce topics: orders, shipping, returns, payments,
product search, discounts, account help, etc.

This is the data the retrieval algorithm (TF-IDF + cosine similarity,
see algorithm.py) searches over before falling back to the LLM.
"""

KNOWLEDGE_BASE = [
    {
        "intent": "track_order",
        "examples": [
            "where is my order",
            "track my order",
            "order status",
            "has my package shipped",
            "when will my order arrive",
        ],
        "answer": (
            "You can track your order from **My Account > Orders > Track Package**. "
            "Once shipped, you'll receive a tracking number by email/SMS. "
            "Standard delivery takes 3-5 business days, express delivery 1-2 business days."
        ),
    },
    {
        "intent": "return_policy",
        "examples": [
            "how do I return an item",
            "return policy",
            "can I get a refund",
            "I want to return my order",
            "exchange a product",
        ],
        "answer": (
            "Most items can be returned within **30 days** of delivery, provided they are unused "
            "and in original packaging. Go to **My Account > Orders > Return Item** to start a return. "
            "Refunds are processed within 5-7 business days after we receive the item."
        ),
    },
    {
        "intent": "payment_methods",
        "examples": [
            "what payment methods do you accept",
            "can I pay with paypal",
            "do you accept credit card",
            "payment options",
            "cash on delivery available",
        ],
        "answer": (
            "We accept Visa, MasterCard, American Express, PayPal, Apple Pay, Google Pay, "
            "and Cash on Delivery (where available). All payments are processed securely with SSL encryption."
        ),
    },
    {
        "intent": "discounts_promo",
        "examples": [
            "do you have any discount codes",
            "is there a sale right now",
            "promo code",
            "coupon not working",
            "any offers today",
        ],
        "answer": (
            "Check our **Deals** page for current promotions. You can apply a coupon code at checkout "
            "in the 'Promo Code' field. Note that codes are case-sensitive and may have minimum order requirements."
        ),
    },
    {
        "intent": "product_search",
        "examples": [
            "do you have running shoes",
            "looking for a laptop",
            "show me wireless headphones",
            "search for a jacket",
            "find me a smartphone under $500",
        ],
        "answer": (
            "I can help you find products! Try using the search bar with specific keywords (brand, category, "
            "price range), or tell me what you're looking for and I'll point you to the right category."
        ),
    },
    {
        "intent": "cancel_order",
        "examples": [
            "cancel my order",
            "I want to cancel",
            "how to cancel purchase",
            "stop my order from shipping",
        ],
        "answer": (
            "Orders can be cancelled within 1 hour of placing them from **My Account > Orders > Cancel Order**. "
            "If it has already shipped, you'll need to request a return once it arrives instead."
        ),
    },
    {
        "intent": "account_help",
        "examples": [
            "I forgot my password",
            "how do I create an account",
            "update my email address",
            "delete my account",
            "login issues",
        ],
        "answer": (
            "For account help, go to **My Account > Settings**. Forgotten your password? Use the "
            "'Forgot Password' link on the login page to reset it via email."
        ),
    },
    {
        "intent": "shipping_cost",
        "examples": [
            "how much is shipping",
            "shipping cost",
            "is delivery free",
            "shipping fee to my country",
        ],
        "answer": (
            "Standard shipping is **free on orders over $50**; otherwise a flat fee of $4.99 applies. "
            "Express shipping costs $12.99 regardless of order size. International shipping rates vary by destination."
        ),
    },
    {
        "intent": "product_availability",
        "examples": [
            "is this item in stock",
            "when will it be back in stock",
            "out of stock notification",
            "restock date",
        ],
        "answer": (
            "If an item is out of stock, you can click **'Notify Me'** on the product page to get an email "
            "the moment it's back in stock. Restock timing varies by supplier, typically 1-3 weeks."
        ),
    },
    {
        "intent": "greeting",
        "examples": ["hi", "hello", "hey there", "good morning", "good evening"],
        "answer": "Hello! 👋 I'm ShopMate AI, your shopping assistant. Ask me about orders, returns, shipping, payments, or products!",
    },
    {
        "intent": "thanks",
        "examples": ["thank you", "thanks a lot", "appreciate it", "thanks for the help"],
        "answer": "You're welcome! Is there anything else I can help you with today? 😊",
    },
]
