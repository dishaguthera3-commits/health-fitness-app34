# app.py
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# ----------------------------
# PAGE CONFIGURATION
# ----------------------------
st.set_page_config(page_title="AI Health & Wellness Advisor",
                   layout="wide",
                   page_icon="💪")

st.title("🌍 Sustainable Development Goal 3: Good Health & Well-Being")
st.markdown("""
This intelligent web app uses AI to analyze your **body metrics** and recommend a 
**personalized fitness, diet, and hydration plan** — promoting overall well-being.
""")

# ----------------------------
# SYNTHETIC TRAINING DATA
# ----------------------------
def generate_data(n=300):
    np.random.seed(42)
    data = pd.DataFrame({
        "age": np.random.randint(18, 45, n),
        "gender": np.random.choice(["male", "female"], n),
        "height": np.random.randint(150, 190, n),
        "weight": np.random.randint(45, 110, n),
        "exercise_level": np.random.choice(["sedentary", "light", "moderate", "active", "very active"], n),
        "water_intake": np.random.randint(3, 12, n),
    })
    # Derived BMI
    data["bmi"] = data["weight"] / ((data["height"] / 100) ** 2)

    # Outputs for regression
    data["calories"] = 1200 + data["bmi"] * 25 + np.random.randint(-200, 200, n)
    data["protein"] = 50 + (data["bmi"] / 2) + np.random.randint(-10, 10, n)
    data["carbs"] = 100 + data["bmi"] * 2 + np.random.randint(-30, 30, n)
    data["fats"] = 30 + data["bmi"] * 0.5 + np.random.randint(-5, 5, n)

    # Classification target
    data["workout_type"] = np.where(data["bmi"] < 18.5, "Muscle Gain",
                            np.where(data["bmi"] < 25, "Balanced Fitness",
                            np.where(data["bmi"] < 30, "Fat Loss", "Intense Fat Burn")))
    return data

# Generate and split
df = generate_data()
features = ["age", "height", "weight", "water_intake"]
X = df[features]
y_cal = df[["calories", "protein", "carbs", "fats"]]
y_ex = df["workout_type"]

# Train models
X_train, X_test, y_train, y_test = train_test_split(X, y_cal, test_size=0.2, random_state=42)
regressor = RandomForestRegressor(n_estimators=150, random_state=42)
regressor.fit(X_train, y_train)

X_train2, X_test2, y_train2, y_test2 = train_test_split(X, y_ex, test_size=0.2, random_state=42)
classifier = DecisionTreeClassifier(max_depth=6, random_state=42)
classifier.fit(X_train2, y_train2)

# ----------------------------
# USER INPUT SECTION
# ----------------------------
st.sidebar.header("🧍‍♀️ Enter Your Details")

age = st.sidebar.slider("Age", 18, 45, 25)
gender = st.sidebar.selectbox("Gender", ["male", "female"])
height = st.sidebar.slider("Height (cm)", 140, 200, 170)
weight = st.sidebar.slider("Weight (kg)", 40, 120, 65)
exercise_level = st.sidebar.selectbox("Exercise Level",
                                      ["sedentary", "light", "moderate", "active", "very active"])
water = st.sidebar.slider("Water Intake (cups/day)", 1, 15, 6)

bmi = weight / ((height / 100) ** 2)

# Predict
input_df = pd.DataFrame([[age, height, weight, water]], columns=features)
pred_macros = regressor.predict(input_df)
pred_workout = classifier.predict(input_df)[0]

calories, protein, carbs, fats = pred_macros[0]

# ----------------------------
# DISPLAY RESULTS
# ----------------------------
st.subheader("🧠 AI Analysis Results")

col1, col2 = st.columns(2)
with col1:
    st.metric("Your BMI", f"{bmi:.2f}")
    if bmi < 18.5:
        st.warning("Underweight — Focus on nutrient-dense foods!")
    elif bmi < 25:
        st.success("Normal range — Maintain balanced nutrition 💚")
    elif bmi < 30:
        st.warning("Overweight — Increase activity, watch calories ⚠️")
    else:
        st.error("Obese — Consult a dietician for safe fat loss 🚑")

with col2:
    st.metric("Recommended Workout Plan", pred_workout)
    st.caption("AI-suggested training goal based on BMI and lifestyle factors.")

st.divider()

# ----------------------------
# DIETARY PLAN DISPLAY
# ----------------------------
st.header("🥗 Personalized Nutrition Plan")

colA, colB, colC, colD = st.columns(4)
colA.metric("Calories", f"{calories:.0f} kcal")
colB.metric("Protein", f"{protein:.1f} g")
colC.metric("Carbs", f"{carbs:.1f} g")
colD.metric("Fats", f"{fats:.1f} g")

# Pie chart
fig, ax = plt.subplots()
labels = ["Protein", "Carbs", "Fats"]
sizes = [protein, carbs, fats]
ax.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90)
ax.axis('equal')
st.pyplot(fig)

st.markdown("### 🍽 Suggested Daily Diet Breakdown")

if pred_workout == "Muscle Gain":
    st.markdown("""
    **Breakfast:** Oats with milk, eggs, nuts, banana  
    **Lunch:** Grilled chicken, brown rice, veggies  
    **Snacks:** Protein shake, peanut butter sandwich  
    **Dinner:** Fish, quinoa, and spinach  
    """)
elif pred_workout == "Fat Loss":
    st.markdown("""
    **Breakfast:** Boiled eggs, green tea, avocado toast  
    **Lunch:** Grilled tofu/chicken salad  
    **Snacks:** Almonds, cucumber slices  
    **Dinner:** Soup and steamed vegetables  
    """)
elif pred_workout == "Balanced Fitness":
    st.markdown("""
    **Breakfast:** Smoothie with fruits and oats  
    **Lunch:** Lentils, rice, vegetables  
    **Snacks:** Yogurt, seeds, fruit  
    **Dinner:** Chapati, paneer, salad  
    """)
else:
    st.markdown("""
    **Breakfast:** Low-fat yogurt with oats and berries  
    **Lunch:** Steamed veggies, quinoa, and lean protein  
    **Snacks:** Boiled chickpeas  
    **Dinner:** Soup and salad  
    """)

# ----------------------------
# EXERCISE PLAN
# ----------------------------
st.header("🏋️ Exercise Recommendations")

if pred_workout == "Muscle Gain":
    exercises = ["Pushups", "Squats", "Bench Press", "Pull-ups", "Deadlifts"]
elif pred_workout == "Fat Loss":
    exercises = ["Jump Rope", "HIIT", "Running", "Cycling", "Burpees"]
elif pred_workout == "Balanced Fitness":
    exercises = ["Yoga", "Swimming", "Brisk Walking", "Light Strength"]
else:
    exercises = ["HIIT", "Planks", "Mountain Climbers", "Running"]

st.write(", ".join(exercises))
st.info("💧 Drink at least " + str(water + 2) + " cups of water daily to stay hydrated.")

st.divider()
st.markdown("### 🌿 Powered by AI · Built for SDG 3: Good Health & Well-Being")

