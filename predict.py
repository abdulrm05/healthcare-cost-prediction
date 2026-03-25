import pandas as pd
import joblib

# Load trained model
model = joblib.load("models/linear_model.pkl")

def get_user_input():
    print("Enter user details:")

    age = int(input("Age: "))
    sex = int(input("Sex (0 = male, 1 = female): "))
    bmi = float(input("BMI: "))
    children = int(input("Number of children: "))
    smoker = int(input("Smoker (0 = no, 1 = yes): "))

    print("\nRegion options:")
    print("1 = northeast, 2 = northwest, 3 = southeast, 4 = southwest")
    region = int(input("Choose region (1-4): "))

    # Encode region (same as training!)
    region_northwest = 1 if region == 2 else 0
    region_southeast = 1 if region == 3 else 0
    region_southwest = 1 if region == 4 else 0

    # Create dataframe
    user_data = pd.DataFrame({
        "age": [age],
        "sex": [sex],
        "bmi": [bmi],
        "children": [children],
        "smoker": [smoker],
        "region_northwest": [region_northwest],
        "region_southeast": [region_southeast],
        "region_southwest": [region_southwest]
    })

    return user_data

def main():
    user_data = get_user_input()

    prediction = model.predict(user_data)[0]

    print("\n💰 Predicted Healthcare Cost: ${:.2f}".format(prediction))

if __name__ == "__main__":
    main()