
from flask import Flask, render_template, request,redirect,flash, session
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from flask import make_response

import torch
from datasets import Dataset, DatasetDict
import pandas as pd
import numpy as np
np.NaN = np.nan 
from torch.utils.data import DataLoader, TensorDataset
import prokbert
from prokbert.sequtils import *
from Bio.Seq import Seq
import pkg_resources
from flask import jsonify  
import shutil
import re
import os

app = Flask(__name__)
app.secret_key = 'Hello_world'  # Required for flash messages

progress_tracker = {"progress": 0, "status": "Idle"}
# Allowed file extensions
ALLOWED_FASTA = {'fasta'}
ALLOWED_GFF = {'gff', 'gff3'}

def allowed_file(filename, allowed_extensions):
    """Check if the uploaded file has a valid extension."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed_extensions

def basic_fasta_validation(filepath):
    """Fastest basic validation of a FASTA file using regular expressions."""
    try:
        with open(filepath, "r") as file:
            lines = file.readlines()

        if not lines:
            return False

        if not lines[0].startswith(">"):
            return False

        for line in lines[1:]:
            line = line.strip().upper()
            if line and not re.match(r"^[ATCGN-]+$", line):
                return False

        return True

    except FileNotFoundError:
        return False
    except Exception:
        return False
    
    
def validate_gff(filepath):
    try:
        with open(filepath, "r") as file:
            for line in file:
                line = line.strip()

                if line == "##FASTA":
                    break  # Stop checking at the FASTA section

                if not line or line.startswith("#"):
                    continue

                fields = line.split("\t")
                if len(fields) != 9:
                    return False  # Incorrect column count

                if not fields[3].isdigit() or not fields[4].isdigit():
                    return False  # Invalid start or end

                if fields[6] not in ["+", "-", "."]:
                    return False  # Invalid strand

                if int(fields[3]) > int(fields[4]):
                    return False  # start > end

                if fields[2].lower() == "cds" and fields[7] not in ['0', '1', '2', '.']:
                    return False  # Invalid phase for CDS


        return True

    except (FileNotFoundError, ValueError, Exception):
        return False

    

# Paths to different models
MODEL_PATHS = {
    "general": "general_model",
    "staphylococcus": "staphylococcus_model",
    "acinetobacter": "baumanni",
    "ecoli": "ecoli_model"
}

# Load all models and tokenizers into memory
models = {}
tokenizers = {}

for model_name, path in MODEL_PATHS.items():
    if not os.path.exists(path):
        shutil.unpack_archive(f"{path}.zip", path)
    models[model_name] = AutoModelForSequenceClassification.from_pretrained(path, trust_remote_code=True)
    tokenizers[model_name] = AutoTokenizer.from_pretrained(path, trust_remote_code=True)

def reverse_complement_dna(dna_seq):
    return str(Seq(dna_seq).reverse_complement())

def parse_gff(file_path):
    data = []
    with open(file_path, "r") as file:
        for line in file:
            if line.startswith("#") or line.startswith(">"):
                continue
            fields = line.strip().split("\t")
            if len(fields) < 9:
                continue
            
            seq_id, _, feature_type, start, end, _, strand, _, attributes = fields
            attr_dict = {attr.split("=")[0]: attr.split("=")[1] for attr in attributes.split(";") if "=" in attr}
            data.append({
                "fasta_id": seq_id,
                "Feature_Type": feature_type,
                "Gene_Start": int(start),
                "Gene_End": int(end),
                "orientation": strand,
                "Gene": attr_dict.get("gene"),
                "Locus_Tag": attr_dict.get("locus_tag"),
                "Product": attr_dict.get("product")
            })
    return pd.DataFrame(data)

def extract_sequence(row):
    min_length, max_length = 81, 190
    seq = row["sequence"]
    seq_length = len(seq)

    if row['orientation'] == '+':
        gene_start = row["Gene_Start"]
        if gene_start < min_length:
            return None
        extracted_seq = seq[max(0, gene_start - max_length - 1): gene_start - 1+10]
    else:
        gene_end = row["Gene_End"]
        extracted_seq = seq[gene_end-10: min(seq_length, gene_end + max_length)]
        if len(extracted_seq) < min_length:
            return None
    return extracted_seq

def sliding_window_promoters(promoter_df, window_size=81, step_size=1):
    segments = []

    for idx, row in promoter_df.iterrows():
        fasta_id = row['fasta_id']
        promoter_seq = row['sequence']  # Use correct column name
        promoter_start_forward = row['Gene_Start'] - 190  # Always starts 190 bp before Gene Start
        promoter_start_reverse=row['Gene_End']-10
        Strand=row['orientation']

        if not promoter_seq or len(promoter_seq) < window_size:
            continue

        # Extract species name from description (Ensure description exists)
        species_name = row['description'].split(" ", 1)[1] if " " in row['description'] else row['description']

        for offset in range(0, len(promoter_seq) - window_size + 1, step_size):
          if Strand=='+':
            segment = promoter_seq[offset:offset + window_size]
            segment_start = promoter_start_forward + offset
            segment_end = segment_start + window_size
          else:
            segment=reverse_complement_dna(promoter_seq[offset:offset+window_size])
            segment_start=promoter_start_reverse+offset
            segment_end=segment_start+window_size

          # Copy existing metadata but exclude 'Promoter_Sequence'
          segment_entry = row.drop(labels=['sequence']).to_dict()
          segment_entry.update({
                "segment_id": offset,
                "L": len(segment),
                "segment_start": segment_start,
                "segment_end": segment_end,
                "segment": segment,  # New sequence segment
                "SpeciesName": species_name  # Include extracted species name
            })

          segments.append(segment_entry)

    return pd.DataFrame(segments)

def tokenize_function_test(examples,selected_model):
    # Tokenize the input sequences
    encoded = tokenizers[selected_model].batch_encode_plus(
        examples["segment"],
        padding=True,
        add_special_tokens=True,
        return_tensors="pt",
    )
    return encoded

def predict_promoters(model, tokenized_dataset_test, test_df, batch_size=64, device=None):

    # Use provided device or detect automatically
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.to(device)
    model.eval()  # Set model to evaluation mode

    # Extract tokenized inputs
    tokenized = tokenized_dataset_test['test']
    input_ids = torch.tensor(tokenized[:]['input_ids'])
    attention_mask = torch.tensor(tokenized[:]['attention_mask'])

    # Create DataLoader
    dataset = TensorDataset(input_ids, attention_mask)
    dataloader = DataLoader(dataset, batch_size=batch_size)

    all_logits = []

    # Perform batched inference
    with torch.no_grad():
        for batch in dataloader:
            b_input_ids = batch[0].to(device)
            b_attention_mask = batch[1].to(device)
            outputs = model(input_ids=b_input_ids, attention_mask=b_attention_mask)
            all_logits.append(outputs.logits.cpu())  # Move back to CPU

    # Concatenate logits from all batches
    logits = torch.cat(all_logits, dim=0).numpy()  # Convert to NumPy

    # Convert logits to probabilities using softmax
    probabilities = np.exp(logits) / np.sum(np.exp(logits), axis=1, keepdims=True)

    # Get predicted class labels
    predicted_labels = np.argmax(logits, axis=-1)

    # Create DataFrame with predictions
    df_results = pd.DataFrame({
        "Fasta_id": test_df['fasta_id'],
        "Feature_type": test_df['Feature_Type'],
        "Gene_Start": test_df["Gene_Start"],
        "Gene_End": test_df['Gene_End'],
        'Gene_Name': test_df['Gene'],
        'Locus_Tag': test_df['Locus_Tag'],
        'Product': test_df['Product'],
        "SpeciesName": test_df['SpeciesName'],
        "length": test_df['L'],
        "strand": test_df['Strand'],
        "segment": test_df['segment'],  # If applicable
        'segment_start': test_df['segment_start'],
        'segment_end': test_df['segment_end'],
        "predicted_label": predicted_labels,
        "prob_non_promoter": probabilities[:, 0],  # Probability for class 0
        "prob_promoter": probabilities[:, 1]  # Probability for class 1
    })

    return df_results



@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    progress_tracker["progress"] = 0
    progress_tracker["status"] = "Starting prediction..."
  
    if request.method == 'POST':
        selected_model = request.form.get("selected_model", "general")

        # Check if files are present
        if 'fasta_file' not in request.files or 'gff_file' not in request.files:
            flash('❌ Both FASTA and GFF files are required!', 'error')
            return redirect('/')

        fasta_file = request.files['fasta_file']
        gff_file = request.files['gff_file']

        # Validate FASTA file
        if not (fasta_file and allowed_file(fasta_file.filename, ALLOWED_FASTA)):
            flash('❌ Invalid FASTA file. Only .fasta files are allowed!', 'error')
            return redirect('/')

        # Validate GFF file
        if not (gff_file and allowed_file(gff_file.filename, ALLOWED_GFF)):
            flash('❌ Invalid GFF file. Only .gff or .gff3 files are allowed!', 'error')
            return redirect('/')
        
        os.makedirs("uploads", exist_ok=True)
        fasta_path, gff_path = os.path.join("uploads", fasta_file.filename), os.path.join("uploads", gff_file.filename)
        fasta_file.save(fasta_path), gff_file.save(gff_path)

        if not basic_fasta_validation(fasta_path):
            flash('❌ Invalid FASTA file content!', 'error')
            os.remove(fasta_path) # delete uploaded invalid file
            os.remove(gff_path) # delete uploaded gff file too.
            return redirect('/')
    
        if not validate_gff(gff_path):
            flash('❌ Invalid GFF file content!', 'error')
            os.remove(fasta_path)
            os.remove(gff_path)
            return redirect('/')
        
        progress_tracker["status"] = "Validating input files..."
        progress_tracker["progress"] = 5
        
        sequences = load_contigs(fasta_path, IsAddHeader=True, adding_reverse_complement=False, AsDataFrame=True)
        sequences=sequences.drop(columns=['orientation'])

        annotations_df = parse_gff(gff_path)

        merged_df = annotations_df.merge(sequences, on=['fasta_id'])
        merged_df["sequence"] = merged_df.apply(extract_sequence, axis=1)

        final_df = merged_df.dropna(subset=["sequence"])
        progress_tracker["status"] = "Reading and integrating genome annotations..."
        progress_tracker["progress"] = 15

        segmentdb = sliding_window_promoters(final_df, window_size=81, step_size=1)
        segmentdb=segmentdb.rename(columns={'orientation':'Strand'})
        progress_tracker["status"] = "Slicing genomic data for promoter scanning..."
        progress_tracker["progress"] = 50

        test_df =segmentdb
        test= Dataset.from_pandas(test_df)
        dataset_dict_test = DatasetDict({"test": test,})
    
        test_randomize_dataset =dataset_dict_test
        test_randomize_dataset.flatten_indices()
        
        tokenized_dataset_test = test_randomize_dataset.map(
                  lambda examples: tokenize_function_test(examples, selected_model),batched=True)
        
        progress_tracker["status"] = "Formatting sequences for the model..."
        progress_tracker["progress"] = 70

        df_predictions = predict_promoters(models[selected_model], tokenized_dataset_test, test_df)
        promoters=df_predictions[df_predictions['predicted_label']==1]

        aggregated = promoters.groupby('Gene_Name').agg({
            'segment_start': 'min',
            'segment_end': 'max',
            'Fasta_id': 'first',
            'SpeciesName': 'first',
            'Feature_type': 'first',
            'Gene_Start': 'first',
            'Gene_End': 'first',
            'Locus_Tag': 'first',
            'Product': 'first',
            'strand': 'first'
        }).reset_index()

        # Extract the genome sequence for the promoter segments
        genome_seq = sequences.loc[0, 'sequence']  # Assuming column name is exactly this

        # Function to extract sequence segment for each gene
        def extract_segment(row):
            return genome_seq[row['segment_start'] - 1 : row['segment_end']]

        aggregated['segment'] = aggregated.apply(extract_segment, axis=1)

        # Store aggregated data in session (this avoids saving to CSV)
        session['aggregated_data'] = aggregated.to_dict(orient='records')

        progress_tracker["status"] = "Done!"
        progress_tracker["progress"] = 100

        # Redirect to the result page
        return redirect('/result')
    
@app.route('/result')
def result():
    # Retrieve the aggregated data from the session
    aggregated_data = session.get('aggregated_data')

    if not aggregated_data:
        return "No prediction results found. Please make a prediction first."

    # Prepare data for display
    display_data = []

    for row in aggregated_data:
        # First line: gene info
        gene_line = f"{row['Gene_Name']} {row['Gene_Start']} {row['Gene_End']} {row['strand']} {row['Feature_type']} {row['Locus_Tag']} {row['Product']}"
        
        # Second line: promoter segment
        promoter_line = f"{row['segment']} ({row['segment_start']} - {row['segment_end']})"

        # Append tuple of lines
        display_data.append((gene_line, promoter_line))

    # Render the result page with the display_data
    return render_template('result.html', display_data=display_data)

@app.route('/download_txt')
def download_txt():
    # Retrieve the aggregated data from the session
    aggregated_data = session.get('aggregated_data')

    if not aggregated_data:
        return "No data available to download."

    # Prepare the content for the text file
    file_content = []

    for row in aggregated_data:
        # Format each line
        gene_line = f"Gene Name: {row['Gene_Name']}, Start: {row['Gene_Start']}, End: {row['Gene_End']}, Strand: {row['strand']}, Feature Type: {row['Feature_type']}, Locus Tag: {row['Locus_Tag']}, Product: {row['Product']}"
        promoter_line = f"Promoter Segment: {row['segment']} ({row['segment_start']} - {row['segment_end']})"
        
        # Add both lines to the content
        file_content.append(f"{gene_line}\n{promoter_line}\n")
    
    # Join the content into a single string
    file_content_str = "\n\n".join(file_content)

    # Create a response with the text file content
    response = make_response(file_content_str)
    response.headers['Content-Type'] = 'text/plain'
    response.headers['Content-Disposition'] = 'attachment; filename=prediction_results.txt'

    return response

@app.route('/progress')
def progress():
    return jsonify(progress_tracker)    

if __name__ == '__main__':
    app.run(debug=True)
