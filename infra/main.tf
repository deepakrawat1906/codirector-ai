terraform {
  required_version = ">= 1.5.0"
  required_providers {
    docker = {
      source  = "kreuzwerker/docker"
      version = "~> 3.0.0"
    }
  }
}

provider "docker" {}

# ---------------------------------------------------------------------------
# Network & shared storage
# ---------------------------------------------------------------------------

resource "docker_network" "codirector_net" {
  name = "codirector_network"
}

resource "docker_volume" "ollama_storage" {
  name = "ollama_storage"
}

# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------

# Builds the Streamlit app image directly from the repo Dockerfile.
resource "docker_image" "codirector_app" {
  name = var.app_image_tag

  build {
    context    = "${path.module}/.."
    dockerfile = "Dockerfile"
  }
}

# ---------------------------------------------------------------------------
# Containers
# ---------------------------------------------------------------------------

resource "docker_container" "ollama" {
  name  = "codirector-ollama"
  image = var.ollama_image

  ports {
    internal = var.ollama_port
    external = var.ollama_port
  }

  volumes {
    volume_name    = docker_volume.ollama_storage.name
    container_path = "/root/.ollama"
  }

  networks_advanced {
    name = docker_network.codirector_net.name
  }
}

resource "docker_container" "codirector_app" {
  name  = "codirector-app"
  image = docker_image.codirector_app.image_id

  ports {
    internal = var.app_port
    external = var.app_port
  }

  # Inside the shared docker network, Ollama resolves by container name.
  env = [
    "OLLAMA_HOST=http://${docker_container.ollama.name}:${var.ollama_port}"
  ]

  volumes {
    host_path      = "${path.module}/../temp"
    container_path = "/app/temp"
  }
  volumes {
    host_path      = "${path.module}/../outputs"
    container_path = "/app/outputs"
  }
  volumes {
    host_path      = "${path.module}/../data"
    container_path = "/app/data"
  }

  networks_advanced {
    name = docker_network.codirector_net.name
  }

  depends_on = [docker_container.ollama]
}
