version 1.0

# CM4AI DREAM Challenge - Protein Localization Prediction.
# Fine-tuned ProtiCelli run by the runner packed inside the weights archive (code/run.py),
# in the organizers' public ProtiCelli image. The seed comes from the clock at run time.

struct PredictionInput {
  String prediction_id
  File microtubules_image
  File nucleus_image
  File er_image
  File fasta_file
  File? mask_image
}

task Predict {
  input {
    Array[PredictionInput] inputs
    File weights
  }

  command <<<
    set -euo pipefail
    WEIGHTS_DIR="$(mktemp -d)"
    python3 -m zipfile -e "~{weights}" "$WEIGHTS_DIR"
    python3 "$WEIGHTS_DIR/code/run.py" \
      --inputs-manifest "~{write_json(inputs)}" \
      --weights-dir "$WEIGHTS_DIR" \
      --seed "$(date +%s)" \
      --output predictions
  >>>

  runtime {
    docker: "quay.io/anvil_dream/blast-proticelli-example@sha256:9e03517cc45ac0ad72386620d34bf24a54a12a297f65ab79a2c2ac9a9debfa18"
  }

  output {
    Array[File] predictions = glob("predictions/*.png")
  }
}
