# Architecture

The thesis proposes an ML decision-support module integrated into the enterprise well-management environment.

```text
ИСУД / source production data
            |
            v
   Integration / ETL layer
            |
            v
   Analytical data storage
            |
            v
   Feature preparation
            |
            v
    ML classification
            |
      +-----+-----+
      |           |
      v           v
 Candidate      SHAP
 ranking       explanations
      |           |
      +-----+-----+
            |
            v
      User interface
            |
            v
   Decision support / GTM program
```

The project materials describe Python, pandas, NumPy, scikit-learn, SHAP, PostgreSQL,
REST API and Power BI as the proposed technology stack.
