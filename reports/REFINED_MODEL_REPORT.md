# Refined WCG Model

## Strategy
This model is a strict implementation of the logic that scored 0.803, with one key enhancement: **Safe Surname Matching**.

### Logic
1.  **Baseline:** Women=1, Men=0.
2.  **Ticket Matching:**
    *   If a Ticket group in Train all died -> Test members die.
    *   If a Ticket group in Train all lived -> Test Boys live.
3.  **Surname Matching (New):**
    *   If Ticket signal is missing, we check the Surname.
    *   **Safety Check:** We only use the Surname signal if *all* passengers with that surname are in the same `Pclass`. This prevents linking a "Smith" in 1st class to a "Smith" in 3rd class.
4.  **Rich Boy Rescue:**
    *   Masters in Pclass 1/2 are explicitly saved if not already caught.

### Corrections
*   **44 Corrections:** This is higher than the previous WCG model (which had ~18). This indicates that the **Surname Matching** successfully linked many more women/boys to their families than Ticket matching alone. This should close the gap to the 0.803+ score.

### Submission
*   File: `submissions/submission_refined.csv`
