'''
Purpose: Filtered to Information Technology sector, applied speaker(CEO, Q&A) to create sentence-level tokenized datasets for 2023-2024 (train) and 2025 (test).

Input: 0.Data/0.Raw/snp500_transcripts23to25.csv
       0.Data/0.Raw/Universe.xlsx
       
Output: 0.Data/1.Interim/Sample_IT_Feb24/sentence_split_train_23_24.csv
        0.Data/1.Interim/Sample_IT_Feb24/sentence_split_test_25.csv
'''


import pandas as pd
import os
import re
from nltk.tokenize import sent_tokenize
from tqdm import tqdm

# =================================================================
# MASTER MAPPING: ALL COMPANIES IN YOUR TRANSCRIPT LIST -> TICKERS
# =================================================================
MASTER_TICKER_MAP = {
    "3M Company": "MMM", "AMETEK, Inc.": "AME", "APA Corporation": "APA", "AT&T Inc.": "T",
    "AbbVie Inc.": "ABBV", "Abbott Laboratories": "ABT", "Accenture plc": "ACN", "Adobe Inc.": "ADBE",
    "Affiliated Managers Group, Inc.": "AMG", "Aflac Incorporated": "AFL", "Agilent Technologies, Inc.": "A",
    "Air Products and Chemicals, Inc.": "APD", "Akamai Technologies, Inc.": "AKAM", "Allegion plc": "ALLE",
    "Alphabet Inc.": "GOOGL", "Altria Group, Inc.": "MO", "Amazon.com, Inc.": "AMZN", "Ameren Corporation": "AEE",
    "American Electric Power Company, Inc.": "AEP", "American Express Company": "AXP", "American International Group, Inc.": "AIG",
    "American Tower Corporation": "AMT", "Ameriprise Financial, Inc.": "AMP", "Amgen Inc.": "AMGN",
    "Amphenol Corporation": "APH", "Analog Devices, Inc.": "ADI", "Aon plc": "AON", "Apartment Income REIT Corp.": "AIRC",
    "Apple Inc.": "AAPL", "Applied Materials, Inc.": "AMAT", "Aptiv PLC": "APTV", "Archer-Daniels-Midland Company": "ADM",
    "Assurant, Inc.": "AIZ", "AutoNation, Inc.": "AN", "AutoZone, Inc.": "AZO", "Autodesk, Inc.": "ADSK",
    "Automatic Data Processing, Inc.": "ADP", "AvalonBay Communities, Inc.": "AVB", "Avery Dennison Corporation": "AVY",
    "BXP, Inc.": "BXP", "Ball Corporation": "BALL", "Bank of America Corporation": "BAC", "Bath & Body Works, Inc.": "BBWI",
    "Baxter International Inc.": "BAX", "Becton, Dickinson and Company": "BDX", "Best Buy Co., Inc.": "BBY",
    "Biogen Inc.": "BIIB", "BlackRock, Inc.": "BLK", "Booking Holdings Inc.": "BKNG", "BorgWarner Inc.": "BWA",
    "Boston Scientific Corporation": "BSX", "Bread Financial Holdings, Inc.": "BFH", "Bristol-Myers Squibb Company": "BMY",
    "Broadcom Inc.": "AVGO", "Brown-Forman Corporation": "BF.B", "C.H. Robinson Worldwide, Inc.": "CHRW",
    "CBRE Group, Inc.": "CBRE", "CF Industries Holdings, Inc.": "CF", "CME Group Inc.": "CME", "CMS Energy Corporation": "CMS",
    "CNX Resources Corporation": "CNX", "CSX Corporation": "CSX", "CVS Health Corporation": "CVS",
    "Capital One Financial Corporation": "COF", "Capri Holdings Limited": "CPRI", "CarMax, Inc.": "KMX",
    "Cardinal Health, Inc.": "CAH", "Carnival Corporation & plc": "CCL", "Caterpillar Inc.": "CAT", "Cencora, Inc.": "COR",
    "CenterPoint Energy, Inc.": "CNP", "Chevron Corporation": "CVX", "Chipotle Mexican Grill, Inc.": "CMG",
    "Chubb Limited": "CB", "Cincinnati Financial Corporation": "CINF", "Cintas Corporation": "CTAS",
    "Cisco Systems, Inc.": "CSCO", "Citigroup Inc.": "C", "Cognizant Technology Solutions Corporation": "CTSH",
    "Colgate-Palmolive Company": "CL", "Comcast Corporation": "CMCSA", "Comerica Incorporated": "CMA",
    "Conagra Brands, Inc.": "CAG", "ConocoPhillips": "COP", "Constellation Brands, Inc.": "STZ",
    "Corning Incorporated": "GLW", "Costco Wholesale Corporation": "COST", "Coterra Energy Inc.": "CTRA",
    "Crown Castle Inc.": "CCI", "Cummins Inc.": "CMI", "D.R. Horton, Inc.": "DHI", "DENTSPLY SIRONA Inc.": "XRAY",
    "DTE Energy Company": "DTE", "DaVita Inc.": "DVA", "Danaher Corporation": "DHR", "Darden Restaurants, Inc.": "DRI",
    "Deere & Company": "DE", "Delta Air Lines, Inc.": "DAL", "Devon Energy Corporation": "DVN",
    "Discover Financial Services": "DFS", "Dollar General Corporation": "DG", "Dollar Tree, Inc.": "DLTR",
    "Dominion Energy, Inc.": "D", "Dover Corporation": "DOV", "Duke Energy Corporation": "DUK", "EOG Resources, Inc.": "EOG",
    "EQT Corporation": "EQT", "Eastman Chemical Company": "EMN", "Ecolab Inc.": "ECL", "Edison International": "EIX",
    "Edwards Lifesciences Corporation": "EW", "Electronic Arts Inc.": "EA", "Elevance Health, Inc.": "ELV",
    "Eli Lilly and Company": "LLY", "Emerson Electric Co.": "EMR", "Entergy Corporation": "ETR", "Equifax Inc.": "EFX",
    "Equity Residential": "EQR", "Essex Property Trust, Inc.": "ESS", "Eversource Energy": "ES", "Exelon Corporation": "EXC",
    "Expedia Group, Inc.": "EXPE", "Exxon Mobil Corporation": "XOM", "F5, Inc.": "FFIV", "FMC Corporation": "FMC",
    "Fastenal Company": "FAST", "FedEx Corporation": "FDX", "Fidelity National Information Services, Inc.": "FIS",
    "Fifth Third Bancorp": "FITB", "First Solar, Inc.": "FSLR", "FirstEnergy Corp.": "FE", "Fiserv, Inc.": "FI",
    "Flowserve Corporation": "FLS", "Fluor Corporation": "FLR", "Ford Motor Company": "F", "Fossil Group, Inc.": "FOSL",
    "Franklin Resources, Inc.": "BEN", "Freeport-McMoRan Inc.": "FCX", "GameStop Corp.": "GME", "Garmin Ltd.": "GRMN",
    "Gen Digital Inc.": "GEN", "General Dynamics Corporation": "GD", "General Electric Company": "GE",
    "General Mills, Inc.": "GIS", "General Motors Company": "GM", "Genuine Parts Company": "GPC",
    "Gilead Sciences, Inc.": "GILD", "Globe Life Inc.": "GL", "H&R Block, Inc.": "HRB", "HP Inc.": "HPQ",
    "Halliburton Company": "HAL", "Harley-Davidson, Inc.": "HOG", "Hasbro, Inc.": "HAS", "Healthpeak Properties, Inc.": "PEAK",
    "Helmerich & Payne, Inc.": "HP", "Hess Corporation": "HES", "Honeywell International Inc.": "HON",
    "Hormel Foods Corporation": "HRL", "Host Hotels & Resorts, Inc.": "HST", "Humana Inc.": "HUM",
    "Huntington Bancshares Incorporated": "HBAN", "Illinois Tool Works Inc.": "ITW", "Intel Corporation": "INTC",
    "Intercontinental Exchange, Inc.": "ICE", "International Business Machines Corporation": "IBM",
    "International Flavors & Fragrances Inc.": "IFF", "International Paper Company": "IP", "Intuit Inc.": "INTU",
    "Intuitive Surgical, Inc.": "ISRG", "Invesco Ltd.": "IVZ", "Iron Mountain Incorporated": "IRM",
    "JPMorgan Chase & Co.": "JPM", "Jacobs Solutions Inc.": "J", "Johnson & Johnson": "JNJ", "Juniper Networks, Inc.": "JNPR",
    "KLA Corporation": "KLAC", "Kellanova": "K", "KeyCorp": "KEY", "Kimberly-Clark Corporation": "KMB",
    "Kimco Realty Corporation": "KIM", "Kinder Morgan, Inc.": "KMI", "Kohl's Corporation": "KSS",
    "L3Harris Technologies, Inc.": "LHX", "Labcorp Holdings Inc.": "LH", "Lam Research Corporation": "LRCX",
    "Leggett & Platt, Incorporated": "LEG", "Lennar Corporation": "LEN", "Lincoln National Corporation": "LNC",
    "Lockheed Martin Corporation": "LMT", "Loews Corporation": "L", "Lowe's Companies, Inc.": "LOW",
    "Lumen Technologies, Inc.": "LUMN", "LyondellBasell Industries N.V.": "LYB", "M&T Bank Corporation": "MTB",
    "Macy's, Inc.": "M", "Marathon Oil Corporation": "MRO", "Marathon Petroleum Corporation": "MPC",
    "Marriott International, Inc.": "MAR", "Marsh & McLennan Companies, Inc.": "MMC", "Martin Marietta Materials, Inc.": "MLM",
    "Masco Corporation": "MAS", "Mastercard Incorporated": "MA", "Mattel, Inc.": "MAT", "McCormick & Company, Incorporated": "MKC",
    "McDonald's Corporation": "MCD", "McKesson Corporation": "MCK", "Medtronic plc": "MDT", "Merck & Co., Inc.": "MRK",
    "MetLife, Inc.": "MET", "Meta Platforms, Inc.": "META", "Microchip Technology Incorporated": "MCHP",
    "Micron Technology, Inc.": "MU", "Microsoft Corporation": "MSFT", "Mohawk Industries, Inc.": "MHK",
    "Molson Coors Beverage Company": "TAP", "Mondelez International, Inc.": "MDLZ", "Monster Beverage Corporation": "MNST",
    "Moody's Corporation": "MCO", "Morgan Stanley": "MS", "Motorola Solutions, Inc.": "MSI", "Murphy Oil Corporation": "MUR",
    "NIKE, Inc.": "NKE", "NOV Inc.": "NOV", "NRG Energy, Inc.": "NRG", "NVIDIA Corporation": "NVDA", "Nasdaq, Inc.": "NDAQ",
    "Navient Corporation": "NAVI", "NetApp, Inc.": "NTAP", "Netflix, Inc.": "NFLX", "Newell Brands Inc.": "NWL",
    "Newmont Corporation": "NEM", "News Corporation": "NWSA", "NextEra Energy, Inc.": "NEE", "NiSource Inc.": "NI",
    "Nordstrom, Inc.": "JWN", "Norfolk Southern Corporation": "NSC", "Northern Trust Corporation": "NTRS",
    "Northrop Grumman Corporation": "NOC", "Nucor Corporation": "NUE", "O'Reilly Automotive, Inc.": "ORLY",
    "O-I Glass, Inc.": "OI", "ONEOK, Inc.": "OKE", "Occidental Petroleum Corporation": "OXY", "Omnicom Group Inc.": "OMC",
    "Oracle Corporation": "ORCL", "PACCAR Inc": "PCAR", "PG&E Corporation": "PCG", "PPG Industries, Inc.": "PPG",
    "PPL Corporation": "PPL", "PVH Corp.": "PVH", "Paramount Skydance Corporation": "PARA", "Parker-Hannifin Corporation": "PH",
    "Patterson Companies, Inc.": "PDCO", "Paychex, Inc.": "PAYX", "Pentair plc": "PNR", "PepsiCo, Inc.": "PEP",
    "Perrigo Company plc": "PRGO", "Pfizer Inc.": "PFE", "Philip Morris International Inc.": "PM", "Phillips 66": "PSX",
    "Pinnacle West Capital Corporation": "PNW", "Pioneer Natural Resources Company": "PXD", "Pitney Bowes Inc.": "PBI",
    "Principal Financial Group, Inc.": "PFG", "Prologis, Inc.": "PLD", "Prudential Financial, Inc.": "PRU",
    "Public Service Enterprise Group Incorporated": "PEG", "Public Storage": "PSA", "PulteGroup, Inc.": "PHM",
    "QUALCOMM Incorporated": "QCOM", "Quanta Services, Inc.": "PWR", "Quest Diagnostics Incorporated": "DGX",
    "RTX Corporation": "RTX", "Ralph Lauren Corporation": "RL", "Range Resources Corporation": "RRC",
    "Regeneron Pharmaceuticals, Inc.": "REGN", "Regions Financial Corporation": "RF", "Republic Services, Inc.": "RSG",
    "Revvity, Inc.": "RVTY", "Robert Half Inc.": "RHI", "Rockwell Automation, Inc.": "ROK", "Roper Technologies, Inc.": "ROP",
    "Ross Stores, Inc.": "ROST", "Royal Caribbean Cruises Ltd.": "RCL", "Ryder System, Inc.": "R", "S&P Global Inc.": "SPGI",
    "SLB N.V.": "SLB", "Salesforce, Inc.": "CRM", "Seagate Technology Holdings plc": "STX", "Sealed Air Corporation": "SEE",
    "Sempra": "SRE", "Simon Property Group, Inc.": "SPG", "Snap-on Incorporated": "SNA", "Southwest Airlines Co.": "LUV",
    "Southwestern Energy Company": "SWN", "Stanley Black & Decker, Inc.": "SWK", "Starbucks Corporation": "SBUX",
    "State Street Corporation": "STT", "Stryker Corporation": "SYK", "Sysco Corporation": "SYY", "T. Rowe Price Group, Inc.": "TROW",
    "TE Connectivity plc": "TEL", "TEGNA Inc.": "TGNA", "Tapestry, Inc.": "TPR", "Target Corporation": "TGT",
    "Tenet Healthcare Corporation": "THC", "Teradata Corporation": "TDC", "Texas Instruments Incorporated": "TXN",
    "Textron Inc.": "TXT", "The AES Corporation": "AES", "The Allstate Corporation": "ALL",
    "The Bank of New York Mellon Corporation": "BK", "The Boeing Company": "BA", "The Campbell's Company": "CPB",
    "The Charles Schwab Corporation": "SCHW", "The Cigna Group": "CI", "The Clorox Company": "CLX",
    "The Coca-Cola Company": "KO", "The Estée Lauder Companies Inc.": "EL", "The Gap, Inc.": "GPS",
    "The Goldman Sachs Group, Inc.": "GS", "The Goodyear Tire & Rubber Company": "GT", "The Hartford Insurance Group, Inc.": "HIG",
    "The Hershey Company": "HSY", "The Home Depot, Inc.": "HD", "The Interpublic Group of Companies, Inc.": "IPG",
    "The J. M. Smucker Company": "SJM", "The Kroger Co.": "KR", "The Macerich Company": "MAC", "The Mosaic Company": "MOS",
    "The PNC Financial Services Group, Inc.": "PNC", "The Procter & Gamble Company": "PG", "The Progressive Corporation": "PGR",
    "The Sherwin-Williams Company": "SHW", "The Southern Company": "SO", "The TJX Companies, Inc.": "TJX",
    "The Travelers Companies, Inc.": "TRV", "The Walt Disney Company": "DIS", "The Western Union Company": "WU",
    "The Williams Companies, Inc.": "WMB", "Thermo Fisher Scientific Inc.": "TMO", "Tractor Supply Company": "TSCO",
    "Trane Technologies plc": "TT", "Transocean Ltd.": "RIG", "Travel + Leisure Co.": "TNL", "Tripadvisor, Inc.": "TRIP",
    "Truist Financial Corporation": "TFC", "Tyson Foods, Inc.": "TSN", "U.S. Bancorp": "USB", "Under Armour, Inc.": "UAA",
    "Union Pacific Corporation": "UNP", "United Parcel Service, Inc.": "UPS", "United Rentals, Inc.": "URI",
    "UnitedHealth Group Incorporated": "UNH", "Universal Health Services, Inc.": "UHS", "Unum Group": "UNM",
    "Urban Outfitters, Inc.": "URBN", "V.F. Corporation": "VFC", "Valero Energy Corporation": "VLO", "Ventas, Inc.": "VTR",
    "VeriSign, Inc.": "VRSN", "Verizon Communications Inc.": "VZ", "Vertex Pharmaceuticals Incorporated": "VRTX",
    "Visa Inc.": "V", "Vornado Realty Trust": "VNO", "Vulcan Materials Company": "VMC", "W.W. Grainger, Inc.": "GWW",
    "WEC Energy Group, Inc.": "WEC", "Walgreens Boots Alliance, Inc.": "WBA", "Walmart Inc.": "WMT",
    "Waste Management, Inc.": "WM", "Waters Corporation": "WAT", "Wells Fargo & Company": "WFC", "Welltower Inc.": "WELL",
    "Western Digital Corporation": "WDC", "Weyerhaeuser Company": "WY", "Whirlpool Corporation": "WHR",
    "Wynn Resorts, Limited": "WYNN", "Xcel Energy Inc.": "XEL", "Xerox Holdings Corporation": "XRX", "Xylem Inc.": "XYL",
    "Yum! Brands, Inc.": "YUM", "Zimmer Biomet Holdings, Inc.": "ZBH", "Zions Bancorporation, National Association": "ZION",
    "Zoetis Inc.": "ZTS", "eBay Inc.": "EBAY"
}

# =================================================================
# HELPER FUNCTIONS
# =================================================================

def split_long_sentence(text, threshold):
    """
    Recursive function to split sentences based on dividers 
    if they exceed the word count threshold.
    """
    words = text.split()
    if len(words) <= threshold:
        return [text]

    split_point_word_idx = int(threshold)
    target_text_cutoff = " ".join(words[:split_point_word_idx])
    cutoff_char_idx = len(target_text_cutoff)

    # Dividers to look for
    dividers = [',', ';', ':']
    best_split_idx = -1
    
    # 1. Look for divider BEFORE the threshold
    for i in range(cutoff_char_idx - 1, -1, -1):
        if text[i] in dividers:
            best_split_idx = i + 1 
            break
    
    # 2. If not found, look for divider AFTER the threshold
    if best_split_idx == -1:
        for i in range(cutoff_char_idx, len(text)):
            if text[i] in dividers:
                best_split_idx = i + 1
                break
    
    # If a divider was found, split and recurse
    if best_split_idx != -1:
        part1 = text[:best_split_idx].strip()
        part2 = text[best_split_idx:].strip()
        if not part2:
            return [part1]
        return split_long_sentence(part1, threshold) + split_long_sentence(part2, threshold)
    
    # If no dividers found, return original
    return [text]

# =================================================================
# PATHS (relative to capstone repo root)
# =================================================================
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(_SCRIPT_DIR)  # capstone root
RAW_DIR = os.path.join(BASE_DIR, "0.Data", "0.Raw")
OUTPUT_DIR = os.path.join(BASE_DIR, "0.Data", "1.Interim", "Sample_IT_Feb24")

# =================================================================
# MAIN PROCESSING ENGINE
# =================================================================

def process_transcripts():
    # INPUT PATHS
    raw_path = os.path.join(RAW_DIR, "snp500_transcripts23to25.csv")
    universe_path = os.path.join(RAW_DIR, "Universe.xlsx")
    
    # CONFIGURATION: Switch sector here
    TARGET_SECTOR = "Information Technology"  # <------ UPDATE FOR EXPERIMENT

    if not os.path.exists(raw_path):
        print(f"[ERROR] {raw_path} not found."); return
    if not os.path.exists(universe_path):
        print(f"[ERROR] {universe_path} not found."); return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. LOAD DATA
    print("--- Loading Datasets ---")
    df = pd.read_csv(raw_path, low_memory=False)
    df_universe = pd.read_excel(universe_path)

    # 2. MAPPING & CONSISTENCY CHECK
    print(f"--- Mapping and Merging for Sector: {TARGET_SECTOR} ---")
    df['mapped_symbol'] = df['companyname'].map(MASTER_TICKER_MAP)
    
    # Clean keys for robust merging
    df['symbol_key'] = df['mapped_symbol'].astype(str).str.strip().str.upper()
    df_universe['symbol_key'] = df_universe['Symbol'].astype(str).str.strip().str.upper()

    # Merge EVERYTHING from Universe onto Transcripts based on Symbol
    # Use inner join to drop any transcript company not present in Universe
    df_merged = df.merge(df_universe, on='symbol_key', how='inner')

    # 3. SECTOR FILTERING
    df_filtered = df_merged[df_merged['GICS Sector Name'] == TARGET_SECTOR].copy()
    
    if df_filtered.empty:
        print(f"[WARNING] No records found for sector: {TARGET_SECTOR}"); return

    # Clean up mapping keys
    df_filtered.drop(columns=['symbol_key', 'mapped_symbol'], inplace=True)

    # 4. SPEAKER & DATE FILTERS
    print("--- Applying Speaker and Date Filters ---")
    mask = (
        (df_filtered['speakertypeid'].astype(str).str.contains('2', na=False)) & 
        (df_filtered['transcriptcomponenttypename'] == 'Presenter Speech')
    )
    df_filtered = df_filtered[mask].copy()
    
    # Date processing (2023 - 2025)
    df_filtered['mostimportantdateutc'] = pd.to_datetime(df_filtered['mostimportantdateutc'], errors='coerce')
    df_filtered['year'] = df_filtered['mostimportantdateutc'].dt.year
    df_filtered = df_filtered[(df_filtered['year'] >= 2023) & (df_filtered['year'] <= 2025)].copy()

    # 5. SENTENCE TOKENIZATION
    print("--- Tokenizing Sentences ---")
    sentence_data = []
    records = df_filtered.to_dict('records')
    
    for row in tqdm(records, desc="Tokenizing"):
        sentences = sent_tokenize(str(row.get('componenttext', '')))
        for i, sent in enumerate(sentences, start=1):
            new_row = row.copy()
            new_row['componenttext'] = sent
            new_row['sentence_number'] = i
            new_row['word_count'] = len(sent.split())
            sentence_data.append(new_row)

    if not sentence_data:
        print("[ERROR] No sentences were tokenized."); return
        
    df_sent = pd.DataFrame(sentence_data)

    # 7. QUINTILE RULE APPLICATION
    print("--- Applying Quintile Split Rule ---")
    threshold = df_sent['word_count'].quantile(0.8)
    print(f"80th Percentile Word Count Threshold: {threshold}")

    final_sentence_data = []
    sent_records = df_sent.to_dict('records')

    for row in tqdm(sent_records, desc="Applying Rule"):
        original_text = row['componenttext']
        
        if row['word_count'] > threshold:
            # Sentence is in top quintile, apply recursive split
            split_versions = split_long_sentence(original_text, threshold)
            
            for i, text_part in enumerate(split_versions, start=1):
                new_split_row = row.copy()
                new_split_row['updated_split'] = text_part
                new_split_row['split_count'] = i
                final_sentence_data.append(new_split_row)
        else:
            # Sentence is below threshold, keep as is
            row['updated_split'] = original_text
            row['split_count'] = 1
            final_sentence_data.append(row)

    df_final_sent = pd.DataFrame(final_sentence_data)
    
    # Remove temporary word_count to match original schema request
    df_final_sent.drop(columns=['word_count'], inplace=True)

    # 8. SAVE FINAL SENTENCE-LEVEL FILES
    print("--- Saving Sentence-Level Files ---")
    df_train_s = df_final_sent[df_final_sent['year'].isin([2023, 2024])]
    df_test_s = df_final_sent[df_final_sent['year'] == 2025]
    
    df_train_s.to_csv(os.path.join(OUTPUT_DIR, 'sentence_split_train_23_24.csv'), index=False)
    df_test_s.to_csv(os.path.join(OUTPUT_DIR, 'sentence_split_test_25.csv'), index=False)

    print(f"\n--- Process Summary ---")
    print(f"Output dir: {OUTPUT_DIR}")
    print(f"Total Unique Companies: {df_filtered['companyname'].nunique()}")
    print(f"Sector Filter Applied: {TARGET_SECTOR}")
    print(f"Rows Saved: {len(df_final_sent)} (Sentence-level)")

if __name__ == "__main__":
    process_transcripts()