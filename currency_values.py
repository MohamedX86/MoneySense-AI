
CURRENCY_VALUES = {
    "0.25 pound": 0.25,
    "0.25 pound m": 0.25,
    "0.50 pound": 0.50,
    "0.50 pound m": 0.50,
    "1 pound": 1,
    "1 pound m": 1,
    "5 pounds": 5,
    "10 pound": 10,
    "10 pound new": 10,
    "20 pounds": 20,
    "50 pounds": 50,
    "100 pounds": 100,
    "200 pounds": 200,
}


def calculate_total(detected_classes):
    total = 0.0

    for class_name in detected_classes:
        value = CURRENCY_VALUES.get(class_name)

        if value is not None:
            total += value

    return round(total, 2)


if __name__ == "__main__":
    test = [
        "100 pounds",
        "50 pounds",
        "20 pounds"
    ]

    print("Detected currencies:", test)
    print("Total amount:", calculate_total(test), "EGP")
