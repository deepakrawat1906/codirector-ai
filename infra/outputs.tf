output "app_url" {
  description = "CoDirector AI Streamlit UI"
  value       = "http://localhost:${var.app_port}"
}

output "ollama_url" {
  description = "Ollama REST API"
  value       = "http://localhost:${var.ollama_port}"
}

output "app_container" {
  description = "Docker container running the Streamlit app"
  value       = docker_container.codirector_app.name
}

output "ollama_container" {
  description = "Docker container running Ollama"
  value       = docker_container.ollama.name
}
