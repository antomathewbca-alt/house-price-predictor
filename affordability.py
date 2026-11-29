"""
Home Affordability & EMI Calculator Module
-------------------------------------------
Calculates:
1. Loan EMI using standard banking compound formula
2. Maximum Affordable Home Price given income, existing debts, down payment, and tenure
3. Amortization breakdown (Principal vs. Interest)
4. Affordability Risk & Debt-to-Income (DTI) evaluation for specific property purchases
"""

import math
import pandas as pd


def calculate_emi(principal: float, annual_rate_pct: float, tenure_years: int) -> float:
    """
    Calculate Monthly Equated Installment (EMI).
    Formula:
        EMI = [P * r * (1+r)^n] / [(1+r)^n - 1]
    where:
        P = Loan Principal (INR)
        r = Monthly Interest Rate (annual rate / 12 / 100)
        n = Total Months (tenure_years * 12)
    """
    if principal <= 0:
        return 0.0
    if annual_rate_pct <= 0:
        return principal / (tenure_years * 12.0)

    r = (annual_rate_pct / 100.0) / 12.0
    n = int(tenure_years * 12)

    numerator = principal * r * math.pow(1.0 + r, n)
    denominator = math.pow(1.0 + r, n) - 1.0

    if denominator == 0:
        return 0.0

    return float(numerator / denominator)


def calculate_max_affordable_loan(available_monthly_emi: float, annual_rate_pct: float, tenure_years: int) -> float:
    """
    Reverse calculate max borrowing capacity given max affordable monthly EMI.
    """
    if available_monthly_emi <= 0:
        return 0.0
    if annual_rate_pct <= 0:
        return available_monthly_emi * (tenure_years * 12.0)

    r = (annual_rate_pct / 100.0) / 12.0
    n = int(tenure_years * 12)

    denominator = r * math.pow(1.0 + r, n)
    numerator = math.pow(1.0 + r, n) - 1.0

    loan_amount = available_monthly_emi * (numerator / denominator)
    return float(loan_amount)


def analyze_home_affordability(
    monthly_income: float,
    existing_monthly_emi: float,
    available_down_payment: float,
    property_price_lakhs: float = None,
    annual_rate_pct: float = 8.5,
    tenure_years: int = 20,
    dti_cap_pct: float = 45.0
) -> dict:
    """
    Comprehensive affordability analysis.
    
    Parameters:
        monthly_income: Gross or net monthly household income (INR)
        existing_monthly_emi: Total monthly obligations/existing debts (INR)
        available_down_payment: Cash savings available for down payment (INR)
        property_price_lakhs: Target property price in Lakhs (optional)
        annual_rate_pct: Home loan interest rate (default 8.5%)
        tenure_years: Loan duration in years (default 20)
        dti_cap_pct: Max allowed debt-to-income ratio (default 45%)
    
    Returns:
        Dictionary with max budget, EMI analysis, loan requirements, and affordability verdict.
    """
    # Max allowed monthly debt payments according to banking DTI limit
    max_total_monthly_debt = (monthly_income * (dti_cap_pct / 100.0))
    max_allowable_home_emi = max(0.0, max_total_monthly_debt - existing_monthly_emi)

    # Max loan principal borrower qualifies for
    max_loan_principal = calculate_max_affordable_loan(max_allowable_home_emi, annual_rate_pct, tenure_years)
    
    # Max affordable property price = Max loan + Down payment
    max_affordable_property_inr = max_loan_principal + available_down_payment
    max_affordable_property_lakhs = round(max_affordable_property_inr / 100000.0, 2)

    result = {
        "monthly_income": monthly_income,
        "existing_monthly_emi": existing_monthly_emi,
        "available_down_payment_lakhs": round(available_down_payment / 100000.0, 2),
        "interest_rate_pct": annual_rate_pct,
        "tenure_years": tenure_years,
        "max_allowable_home_emi": round(max_allowable_home_emi, 2),
        "max_loan_eligible_lakhs": round(max_loan_principal / 100000.0, 2),
        "max_affordable_property_lakhs": max_affordable_property_lakhs,
        "dti_ratio_pct": round((existing_monthly_emi / monthly_income) * 100.0, 1) if monthly_income > 0 else 0.0
    }

    # If user provided a specific property price to test
    if property_price_lakhs is not None and property_price_lakhs > 0:
        target_property_inr = property_price_lakhs * 100000.0
        required_loan = max(0.0, target_property_inr - available_down_payment)
        required_emi = calculate_emi(required_loan, annual_rate_pct, tenure_years)
        
        total_repayment = required_emi * tenure_years * 12
        total_interest_payable = max(0.0, total_repayment - required_loan)
        
        projected_total_debt = existing_monthly_emi + required_emi
        projected_dti = (projected_total_debt / monthly_income) * 100.0 if monthly_income > 0 else 100.0

        # Assess affordability status
        if projected_dti <= 35.0:
            status = "Highly Comfortable"
            color = "#10B981" # green
            recommendation = "Your debt-to-income ratio is under 35%. This purchase is well within your safe financial capacity."
        elif projected_dti <= 45.0:
            status = "Affordable (Standard Bank Norm)"
            color = "#3B82F6" # blue
            recommendation = "Fits standard banking criteria (under 45% DTI). Keep emergency reserves intact."
        elif projected_dti <= 55.0:
            status = "Budget Stretch"
            color = "#F59E0B" # yellow/amber
            recommendation = "Over 45% DTI. You may need a co-borrower or higher down payment to ease monthly budget stress."
        else:
            status = "High Risk / Over-leveraged"
            color = "#EF4444" # red
            recommendation = "Monthly EMI exceeds 55% of your income. Consider looking at properties priced below your budget limit."

        result.update({
            "target_property_price_lakhs": property_price_lakhs,
            "required_loan_lakhs": round(required_loan / 100000.0, 2),
            "required_monthly_emi": round(required_emi, 2),
            "total_interest_payable_lakhs": round(total_interest_payable / 100000.0, 2),
            "total_loan_repayment_lakhs": round(total_repayment / 100000.0, 2),
            "projected_dti_pct": round(projected_dti, 1),
            "affordability_status": status,
            "status_color": color,
            "recommendation": recommendation
        })

    return result


def generate_amortization_schedule(principal: float, annual_rate_pct: float, tenure_years: int) -> pd.DataFrame:
    """
    Generates a yearly loan amortization schedule.
    """
    if principal <= 0 or tenure_years <= 0:
        return pd.DataFrame()

    r = (annual_rate_pct / 100.0) / 12.0
    n = int(tenure_years * 12)
    emi = calculate_emi(principal, annual_rate_pct, tenure_years)

    balance = principal
    schedule = []

    for year in range(1, tenure_years + 1):
        year_interest = 0.0
        year_principal = 0.0
        
        for _ in range(12):
            if balance <= 0:
                break
            interest = balance * r
            p = min(balance, emi - interest)
            year_interest += interest
            year_principal += p
            balance -= p

        schedule.append({
            "Year": year,
            "EMI (Yearly)": round(emi * 12, 2),
            "Principal Paid (₹)": round(year_principal, 2),
            "Interest Paid (₹)": round(year_interest, 2),
            "Ending Balance (₹)": max(0.0, round(balance, 2))
        })

    return pd.DataFrame(schedule)
