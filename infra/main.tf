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

resource "docker_network" "codirector_net" {
  name = "codirector_network"
}

resource "docker_volume" "ollama_storage" {
  name = "ollama_storage"
}

resource "docker_container" "ollama" {
  name  = "codirector-ollama"
  image = "ollama/ollama:latest"

  ports {
    internal = 11434
    external = 11434
  }

  volumes {
    volume_name    = docker_volume.ollama_storage.name
    container_path = "/root/.ollama"
  }

  networks_advanced {
    name = docker_network.codirector_net.name
  }
}
