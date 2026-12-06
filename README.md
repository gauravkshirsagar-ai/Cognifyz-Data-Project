# 🍽️ Cognifyz Data Science Project

### Restaurant Data Analysis | Cognifyz Technologies Internship

This repository contains my Data Science Internship projects completed as part of the **Cognifyz Technologies Internship Program**.

The project focuses on analyzing restaurant data to discover meaningful insights about restaurant ratings, customer preferences, pricing, online delivery, table booking, and restaurant performance using Python and Data Science techniques.

---

## 🎯 Project Objectives

- Explore and preprocess restaurant datasets.
- Perform descriptive and statistical analysis.
- Analyze restaurant locations and geographical patterns.
- Study table booking and online delivery trends.
- Understand restaurant pricing and rating relationships.
- Perform feature engineering to improve data analysis.
- Build predictive models to estimate restaurant ratings.
- Analyze customer preferences based on cuisines and votes.
- Create meaningful visualizations to communicate insights.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| Pandas | Data Manipulation and Analysis |
| NumPy | Numerical Computing |
| Matplotlib | Data Visualization |
| Seaborn | Statistical Visualization |
| Scikit-learn | Machine Learning and Model Evaluation |

---

## 📂 Project Structure

```text
Cognifyz-Data-Project/
│
├── L 1/
│   ├── Dataset .csv
│   ├── main.py
│   ├── task1_rating_distribution.png
│   ├── task2_descriptive.png
│   ├── task3_geo_analysis.png
│   └── task3_map.png
│
├── L 2/
│   ├── Dataset .csv
│   ├── Dataset_Level2_Engineered.csv
│   ├── level2.py
│   ├── level2_task1_booking_delivery.png
│   ├── level2_task2_price_range.png
│   └── level2_task3_feature_engineering.png
│
├── L 3/
│   ├── Dataset .csv
│   ├── level3.py
│   ├── level3_task1_predictive_modeling.png
│   ├── level3_task2_customer_preference.png
│   └── level3_task3_visualization.png
│
├── Cognifyz_Submission.zip
└── README.md
```

---

# 📊 Level 1 – Data Exploration and Analysis

### Task 1: Data Exploration and Preprocessing

- Explored dataset dimensions and column names.
- Identified and handled missing values.
- Checked and converted data types.
- Analyzed aggregate restaurant ratings.
- Studied rating distribution and class imbalance.

**Output:**

![Rating Distribution](L%201/task1_rating_distribution.png)

### Task 2: Descriptive Analysis

- Calculated descriptive statistical measures.
- Analyzed restaurant distribution by country and city.
- Identified the most popular cuisines.
- Found cities with the highest number of restaurants.

**Output:**

![Descriptive Analysis](L%201/task2_descriptive.png)

### Task 3: Geospatial Analysis

- Analyzed restaurant latitude and longitude.
- Visualized restaurant locations based on ratings.
- Studied geographical patterns.
- Calculated correlation between location and ratings.
- Compared average ratings across cities.

**Outputs:**

![Geospatial Analysis](L%201/task3_geo_analysis.png)

![Restaurant Location Map](L%201/task3_map.png)

---

# 📈 Level 2 – Advanced Data Analysis

### Task 1: Table Booking and Online Delivery

- Calculated the percentage of restaurants offering table booking.
- Analyzed online delivery availability.
- Compared average ratings of restaurants with and without table booking.
- Studied online delivery availability across price ranges.

**Output:**

![Booking and Delivery Analysis](L%202/level2_task1_booking_delivery.png)

### Task 2: Price Range Analysis

- Identified the most common restaurant price range.
- Calculated average ratings for each price range.
- Analyzed rating colors and their relationship with ratings.
- Compared price ranges with rating categories.

**Output:**

![Price Range Analysis](L%202/level2_task2_price_range.png)

### Task 3: Feature Engineering

Created new features to improve the dataset:

- Restaurant Name Length
- Address Length
- Has Table Booking
- Has Online Delivery
- Cuisine Count

Also analyzed correlations between engineered features and aggregate ratings.

**Output:**

![Feature Engineering](L%202/level2_task3_feature_engineering.png)

---

# 🤖 Level 3 – Machine Learning and Customer Insights

### Task 1: Predictive Modeling

Built and compared three Machine Learning regression models:

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor

**Model Evaluation Metrics:**
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

Also analyzed Random Forest feature importance to understand which features contribute most to restaurant rating predictions.

**Output:**

![Predictive Modeling](L%203/level3_task1_predictive_modeling.png)

### Task 2: Customer Preference Analysis

- Identified top-rated cuisines.
- Analyzed the most popular cuisines using total votes.
- Compared cuisine ratings.
- Studied rating distributions for popular cuisines.

**Output:**

![Customer Preference Analysis](L%203/level3_task2_customer_preference.png)

### Task 3: Data Visualization

Created visualizations to understand:

- Restaurant rating distribution.
- Average ratings by cuisine.
- Average ratings by city.
- Relationship between votes and ratings.
- Relationship between average cost and ratings.
- Correlation between important restaurant features.

**Output:**

![Data Visualization](L%203/level3_task3_visualization.png)

---

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/gauravkshirsagar-ai/Cognifyz-Data-Project.git
```

### 2. Navigate to the Project Folder

```bash
cd Cognifyz-Data-Project
```

### 3. Install Required Libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### 4. Run the Python Scripts

Run each script from its respective folder so that the dataset paths work correctly.

**Level 1:**

```bash
cd "L 1"
python main.py
```

**Level 2:**

```bash
cd "../L 2"
python level2.py
```

**Level 3:**

```bash
cd "../L 3"
python level3.py
```

The scripts generate charts and save the output images in their respective folders.

---

## 💡 Skills Demonstrated

- Data Cleaning and Preprocessing
- Exploratory Data Analysis (EDA)
- Statistical Analysis
- Data Visualization
- Geospatial Analysis
- Feature Engineering
- Regression Modeling
- Machine Learning Model Evaluation
- Customer Preference Analysis
- Python Programming

---

## 🚀 Future Improvements

- Build an interactive restaurant analytics dashboard using Power BI.
- Perform hyperparameter tuning to improve predictive model performance.
- Explore additional machine learning algorithms.
- Develop a restaurant rating prediction application.
- Add deeper insights into customer behavior and restaurant performance.

---

## 👨‍💻 Author

**Gaurav Kshirsagar**

GitHub: [gauravkshirsagar-ai](https://github.com/gauravkshirsagar-ai)

---

## ⭐ Acknowledgement

Thanks to **Cognifyz Technologies** for providing the opportunity to work on practical Data Science tasks and improve my skills in data analysis, visualization, and machine learning.

---

*If you find this project useful, feel free to star ⭐ the repository!*
