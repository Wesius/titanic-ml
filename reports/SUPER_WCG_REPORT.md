# Super WCG Model Report

## Strategy: "Rules on Rules"

This model refines the WCG approach by layering strict exclusion/inclusion rules based on detailed data investigation. It avoids the noise of ML entirely.

### The Rules Hierarchy

1.  **Baseline:** Females Live (1), Males Die (0).
2.  **Group Correction (Ticket):**
    *   If a group (Ticket) lives in Train -> Flip Boy to 1.
    *   If a group (Ticket) dies in Train -> Flip Woman to 0.
    *   **Result:** 7 Boys Saved, 26 Women Doomed. (Note: The "Women Doomed" count is higher here because we used stricter Ticket matching, catching more large 3rd class families).
3.  **Doom of the 3rd Class (Family Size):**
    *   If Pclass 3 Woman AND FamilySize > 4 -> Flip to 0.
    *   **Result:** 1 additional Woman Doomed (likely a scattered family member).
4.  **Surname Doom (The "Sage" Rule):**
    *   If Surname has 0% survival in Train (min size > 2) -> Flip Woman to 0.
    *   **Result:** 7 additional Women Doomed. This catches the Sages, Goodwins, etc., who might be on different tickets but share the same fate.
5.  **Boy Rescue (Privilege):**
    *   If Master AND Pclass 1 or 2 -> Flip to 1.
    *   **Result:** 0 corrections (implying the Group Check already caught them or they didn't exist in the "Unknown" state).

## Why this improves on 0.803
The previous WCG model only looked at *Ticket* groups. It missed families like the Sages who traveled on the same *Ticket Prefix* (CA. 2343) but had different *Individual* tickets or were split in the data representation. The **Surname Doom** rule catches these. This reduces False Positives (predicting women survive when they actually died).

## Submission
*   File: `submissions/submission_super_wcg.csv`
