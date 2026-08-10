variable "app_image_tag" {
  description = "Image tag for the CoDirector Streamlit app (local / uat / latest)"
  type        = string
  default     = "codirector-ai:local"
}

variable "ollama_image" {
  description = "Ollama container image"
  type        = string
  default     = "ollama/ollama:latest"
}

variable "app_port" {
  description = "Host port exposed for the Streamlit UI"
  type        = number
  default     = 8501
}

variable "ollama_port" {
  description = "Host port exposed for the Ollama REST API"
  type        = number
  default     = 11434
}
