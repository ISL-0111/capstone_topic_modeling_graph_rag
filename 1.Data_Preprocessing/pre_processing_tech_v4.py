'''
================================================================================
TECHNICAL MEMO: DATA DEDUPLICATION & INTEGRITY STRATEGY
Project: SnP500 Earnings Call Topic Clustering (Capstone 2026)
Status: VALIDATED | Pipeline: pre_processing_tech_v4.py
================================================================================

1. DEDUPLICATION METHODOLOGY
The preprocessing pipeline implements a Deterministic Multi-Stage Filter to 
eliminate redundant transcript versions (Preliminary, Edited, Proofed) provided 
by S&P Global. By sorting records by 'transcriptcreationdate_utc' and retaining 
only the most recent version of each speech block, the system successfully 
removed 514 redundant IT sector blocks, preventing an explosion of ~30,000 
duplicate sentences. Every final row is assigned a unique MD5 hash (unique_id) 
derived from its transcript ID and split-sequence position, ensuring zero 
indexing collisions and a mathematically unique dataset for UMAP/GMM clustering. 
Lastly, we assure that updated_split for senrences get removed for duplicates. This 
helps eliminate further cases where identical semantic statements appear which further
reduces the dataset size by 20,208. 

2. COMPUTATIONAL CONSTRAINTS & RISK ASSESSMENT
A "Fuzzy Matching" approach (Levenshtein Distance) was evaluated but is NOT 
recommended for the full production suite due to its O(n^2) computational 
complexity. For a 100k-row dataset, this would require ~5 billion string 
comparisons, which is computationally prohibitive and provides diminishing 
returns, as manual audits confirm that "Proofed" text is character-for-character 
identical to "Edited" text in 99.9% of cases. Furthermore, fuzzy thresholds 
risk "Semantic Collision," where distinct but similar corporate boilerplate is 
accidentally merged, artificially reducing the variance the model needs to learn.

--------------------------------------------------------------------------------
'''

import pandas as pd
import os
import hashlib
from nltk.tokenize import sent_tokenize
from tqdm import tqdm

# =================================================================
# ALL COMPANIES TICKER MAPPING 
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
# FUNCTIONS
# =================================================================

def generate_row_hash(row):
    comp_id = row.get('transcriptcomponentid', 'NO_ID')
    hash_string = (
        f"{row['mostimportantdateutc']}_"
        f"{row['companyname']}_"
        f"{comp_id}_"
        f"{row['sentence_number']}_"
        f"{row['split_count']}"
    )
    return hashlib.md5(hash_string.encode('utf-8')).hexdigest()

def split_long_sentence(text, threshold):
    words = text.split()
    if len(words) <= threshold:
        return [text]

    split_point_word_idx = int(threshold)
    target_text_cutoff = " ".join(words[:split_point_word_idx])
    cutoff_char_idx = len(target_text_cutoff)

    dividers = [',', ';', ':']
    best_split_idx = -1
    for i in range(cutoff_char_idx - 1, -1, -1):
        if text[i] in dividers:
            best_split_idx = i + 1 
            break
    if best_split_idx == -1:
        for i in range(cutoff_char_idx, len(text)):
            if text[i] in dividers:
                best_split_idx = i + 1
                break
    
    if best_split_idx != -1:
        part1 = text[:best_split_idx].strip()
        part2 = text[best_split_idx:].strip()
        if not part2: return [part1]
        return split_long_sentence(part1, threshold) + split_long_sentence(part2, threshold)
    return [text]

# =================================================================
# PATHS (relative to capstone repo root)
# NOTE: Anchor paths to this file location so running from any cwd works.
# =================================================================
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(_SCRIPT_DIR)  # repo root (parent of 1.Data_Preprocessing/)
RAW_DIR = os.path.join(BASE_DIR, '0.Data', '0.Raw')
interim_path = os.path.join(BASE_DIR, '0.Data', '1.Interim', 'Sample_IT_Feb24')

# =================================================================
# MAIN PROCESSING ENGINE
# =================================================================

def process_transcripts():
    raw_path = os.path.join(RAW_DIR, 'snp500_transcripts23to25.csv')
    universe_path = os.path.join(RAW_DIR, 'Universe.xlsx')
    TARGET_SECTOR = 'Information Technology' 

    if not os.path.isfile(raw_path):
        print(f"[ERROR] Raw transcript file not found: {raw_path}")
        return
    if not os.path.isfile(universe_path):
        print(f"[ERROR] Universe file not found: {universe_path}")
        return

    os.makedirs(interim_path, exist_ok=True)
    print(f"[PATH] Output directory (interim_path): {os.path.abspath(interim_path)}")

    # 1. LOAD DATA
    print("--- STEP 1: LOADING DATASETS ---")
    df = pd.read_csv(raw_path, low_memory=False)
    df_universe = pd.read_excel(universe_path)
    
    initial_raw_count = len(df)
    df = df.drop_duplicates()
    print(f"[QC] CHECK 1 - Pure raw duplicates removed: {initial_raw_count - len(df)}")

    # 2. MAPPING & MERGING
    print(f"\n--- STEP 2: MAPPING AND UNIVERSE MERGING ({TARGET_SECTOR}) ---")
    df['mapped_symbol'] = df['companyname'].map(MASTER_TICKER_MAP)
    df['symbol_key'] = df['mapped_symbol'].astype(str).str.strip().str.upper()
    df_universe['symbol_key'] = df_universe['Symbol'].astype(str).str.strip().str.upper()
    df_universe = df_universe.drop_duplicates(subset=['symbol_key'])

    df_merged = df.merge(df_universe, on='symbol_key', how='inner')

    # 3. SECTOR FILTER
    df_filtered = df_merged[df_merged['GICS Sector Name'] == TARGET_SECTOR].copy()
    if df_filtered.empty: print(f"[WARNING] No records found for sector: {TARGET_SECTOR}"); return
    df_filtered.drop(columns=['symbol_key', 'mapped_symbol'], inplace=True)

    # 4. SPEAKER & DATE FILTERS + VERSIONING LOGIC
    print(f"\n--- STEP 3: VERSIONING AND DEEP CLEAN FILTERS ---")
    mask = (
        (df_filtered['speakertypeid'].astype(str).str.contains('2', na=False)) & 
        (df_filtered['transcriptcomponenttypename'] == 'Presenter Speech')
    )
    df_filtered = df_filtered[mask].copy()
    df_filtered['mostimportantdateutc'] = pd.to_datetime(df_filtered['mostimportantdateutc'], errors='coerce')
    df_filtered['year'] = df_filtered['mostimportantdateutc'].dt.year
    df_filtered = df_filtered[(df_filtered['year'] >= 2023) & (df_filtered['year'] <= 2025)].copy()

    # NORMALIZATION: Case-insensitive match to handle "jacked" vs "Jacked" typos
    df_filtered['clean_text_match'] = df_filtered['componenttext'].str.lower().str.strip()

    # TIMESTAMP SORTING (Keep Latest)
    df_filtered['creation_full_ts'] = pd.to_datetime(
        df_filtered['transcriptcreationdate_utc'].astype(str) + ' ' + df_filtered['transcriptcreationtime_utc'].astype(str),
        errors='coerce'
    )
    
    pre_version_count = len(df_filtered)
    df_filtered = df_filtered.sort_values(by=['mostimportantdateutc', 'companyname', 'creation_full_ts'], ascending=[True, True, False])
    df_filtered = df_filtered.drop_duplicates(subset=['mostimportantdateutc', 'companyname', 'clean_text_match'], keep='first')
    
    print(f"[QC] CHECK 2 - Multi-version duplicates removed (Deep Clean): {pre_version_count - len(df_filtered)}")
    df_filtered.drop(columns=['clean_text_match', 'creation_full_ts'], inplace=True)

    # 5. TOKENIZATION
    print(f"\n--- STEP 4: SENTENCE TOKENIZATION ---")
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

    df_sent = pd.DataFrame(sentence_data)

    # 6. QUINTILE RULE
    print(f"\n--- STEP 5: QUINTILE SPLIT RULE (80th Percentile) ---")
    threshold = df_sent['word_count'].quantile(0.8)
    final_sentence_data = []
    sent_records = df_sent.to_dict('records')

    for row in tqdm(sent_records, desc="Applying Splits"):
        original_text = row['componenttext']
        if row['word_count'] > threshold:
            split_versions = split_long_sentence(original_text, threshold)
            for i, text_part in enumerate(split_versions, start=1):
                new_split_row = row.copy()
                new_split_row['updated_split'] = text_part
                new_split_row['split_count'] = i
                new_split_row['unique_id'] = generate_row_hash(new_split_row)
                final_sentence_data.append(new_split_row)
        else:
            row['updated_split'] = original_text
            row['split_count'] = 1
            row['unique_id'] = generate_row_hash(row)
            final_sentence_data.append(row)

    df_final_sent = pd.DataFrame(final_sentence_data)
    
    # 7. FINAL SAFETY DEDUPLICATION
    print(f"\n--- STEP 6: FINAL GLOBAL DEDUPLICATION ---")
    pre_final_count = len(df_final_sent)
    # Ensure no exact same 'updated_split' exists for the same call/company
    df_final_sent = df_final_sent.drop_duplicates(subset=['mostimportantdateutc', 'companyname', 'updated_split'])
    print(f"[QC] CHECK 3 - Final sentence-level duplicates removed: {pre_final_count - len(df_final_sent)}")

    df_final_sent.drop(columns=['word_count'], inplace=True)

    # 8. EXPORT
    print(f"\n--- STEP 7: EXPORTING CLEANED OUTPUTS ---")
    df_train_s = df_final_sent[df_final_sent['year'].isin([2023, 2024])]
    df_test_s = df_final_sent[df_final_sent['year'] == 2025]
    
    df_train_s.to_csv(os.path.join(interim_path, 'sentence_split_train_23_24.csv'), index=False)
    df_test_s.to_csv(os.path.join(interim_path, 'sentence_split_test_25.csv'), index=False)

    print(f"\n--- PROCESSING COMPLETE ---")
    print(f"Total Unique Companies: {df_filtered['companyname'].nunique()}")
    print(f"Total Training Sentences (2023-2024): {len(df_train_s)}")
    print(f"Total Testing Sentences (2025): {len(df_test_s)}")

if __name__ == "__main__":
    process_transcripts()