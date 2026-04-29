# Titanic Exploratory Analysis

- Rows: 891
- Columns: 12
- Baseline survival rate: 0.384

## Missing Values
```
Cabin          687
Age            177
Embarked         2
PassengerId      0
Survived         0
Pclass           0
Name             0
Sex              0
SibSp            0
Parch            0
Ticket           0
Fare             0
```

## Categorical Cardinality
```
Name        891
Ticket      681
Cabin       147
Embarked      3
Sex           2
```

## Numeric Summary
```
       PassengerId    Survived      Pclass         Age       SibSp       Parch        Fare
count   891.000000  891.000000  891.000000  714.000000  891.000000  891.000000  891.000000
mean    446.000000    0.383838    2.308642   29.699118    0.523008    0.381594   32.204208
std     257.353842    0.486592    0.836071   14.526497    1.102743    0.806057   49.693429
min       1.000000    0.000000    1.000000    0.420000    0.000000    0.000000    0.000000
25%     223.500000    0.000000    2.000000   20.125000    0.000000    0.000000    7.910400
50%     446.000000    0.000000    3.000000   28.000000    0.000000    0.000000   14.454200
75%     668.500000    1.000000    3.000000   38.000000    1.000000    0.000000   31.000000
max     891.000000    1.000000    3.000000   80.000000    8.000000    6.000000  512.329200
```

## Visual Highlights
![survival_by_sex](figures/survival_by_sex.png)
![age_distribution](figures/age_distribution.png)
![pclass_vs_survival](figures/pclass_vs_survival.png)
![correlation_heatmap](figures/correlation_heatmap.png)