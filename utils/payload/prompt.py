# Copyright 2026 NVIDIA Corporation
# SPDX-License-Identifier: Apache-2.0
"""The task every payload asks for: write a product page from a product's details and its customer reviews."""

INSTRUCTION = (
    "You are a copywriter for an online store. Below are a product's details and its customer reviews, and "
    "product photos if there are any. Write the product page: a catchy headline, a three-paragraph description, "
    "five key features as bullet points, a summary of what customers like and dislike, and three frequently "
    "asked questions with their answers."
)

# The photo categories in data/images, and the products each can be
PRODUCTS = {
    "cigarette_box": ["cigarette pack", "menthol cigarettes", "filter cigarettes"],
    "drink_bottle": ["sparkling water", "iced tea", "fruit juice", "cold brew coffee"],
    "drink_can": ["energy drink", "cola", "lemon soda", "ginger ale"],
    "food_bottle": ["soy sauce", "hot sauce", "olive oil", "maple syrup", "ketchup"],
    "food_box": ["breakfast cereal", "crackers", "granola bars", "cookies"],
    "food_package": ["potato chips", "trail mix", "gummy candy", "instant noodles"],
}
BRANDS = [
    "Northfield",
    "Blue Harbor",
    "Sunny Acres",
    "Riverbend",
    "Maple Crest",
    "Red Barn",
    "Pine Hollow",
]
FLAVORS = [
    "sea salt",
    "barbecue",
    "cherry",
    "vanilla",
    "peach",
    "spicy chili",
    "honey",
    "lime",
    "mint",
]
MATERIALS = [
    "aluminum",
    "PET plastic",
    "glass",
    "paperboard",
    "a resealable foil pouch",
]
PARTS = ["front", "back", "cap", "lid", "seal", "label"]
TASTES = ["sweet", "salty", "sour", "spicy", "bland", "strong", "mild"]
NAMES = [
    "Alex",
    "Jordan",
    "Sam",
    "Taylor",
    "Morgan",
    "Casey",
    "Riley",
    "Quinn",
    "Avery",
    "Parker",
]

NOTES = [
    "Made with carefully selected ingredients and no artificial colors.",
    "Packed in {material} that is easy to stack, store and recycle.",
    "Store in a cool, dry place away from direct sunlight.",
    "Once opened, keep it tightly closed and enjoy it within {days} days.",
    "Produced in a facility that also processes milk, soy, wheat and tree nuts.",
    "{brand} has made it with the same {flavor} recipe for {years} years.",
]
REVIEWS = [
    "I buy this {product} every week and the {flavor} taste is exactly what I expected.",
    "The package arrived with a dented {part}, but the {product} inside was fine.",
    "Not my favorite: the {product} is a little too {taste} for me, but my kids love it.",
    "Great value for the {size} size, I keep a few in the pantry at all times.",
    "The {material} packaging is sturdy and keeps the {product} fresh for {days} days after opening.",
    "I compared it with other brands and {brand} is still the best {product} for the money.",
    "Delivery was quick and the {product} arrived well packed. Will order again.",
    "The new {part} design looks nice, but I wish the {product} came in a bigger size.",
    "It tastes {taste} and a bit artificial, so I switched back to my usual {product}.",
    "My whole family likes the {flavor} one best, we finish a pack in {days} days.",
    "The text on the {part} is hard to read, but the ingredient list is short and clear.",
    "Perfect for road trips and lunch boxes, and it fits in a cup holder or a backpack.",
]


def listing(rng, category):
    """A product's details, then customer reviews without end; the caller cuts it to its token budget."""
    product, brand, flavor = (
        rng.choice(PRODUCTS[category]),
        rng.choice(BRANDS),
        rng.choice(FLAVORS),
    )
    size = f"{rng.choice([8, 12, 16, 24, 32])} oz"

    def fill(template):
        return template.format(
            product=product,
            brand=brand,
            flavor=flavor,
            size=size,
            material=rng.choice(MATERIALS),
            part=rng.choice(PARTS),
            taste=rng.choice(TASTES),
            days=rng.randint(3, 30),
            years=rng.randint(5, 90),
        )

    yield (
        f"Product: {brand} {flavor.title()} {product.title()}, {size}\n"
        f"Price: ${rng.randint(1, 30)}.{rng.randint(0, 99):02d}\n"
        f"Seller notes: {' '.join(fill(note) for note in rng.sample(NOTES, 3))}\n"
        "Customer reviews:"
    )
    while True:
        review = " ".join(
            fill(sentence) for sentence in rng.sample(REVIEWS, rng.randint(1, 3))
        )
        yield f"\n{rng.choice(NAMES)} ({rng.randint(1, 5)} stars): {review}"
