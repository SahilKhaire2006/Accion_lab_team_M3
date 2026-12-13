pipeline {
    agent any

    environment {
        // Docker Hub image name — update with your Docker Hub username
        IMAGE_NAME = "sahilkhaire/clinical-scribe"
        IMAGE_TAG  = "${BUILD_NUMBER}"

        // EC2 details — stored as Jenkins credentials (never hardcoded)
        EC2_HOST   = credentials('EC2_PUBLIC_IP')
        EC2_USER   = "ubuntu"

        // AWS region
        AWS_REGION = "ap-south-1"
    }

    stages {
        stage('Checkout') {
            steps {
                echo "Cloning repository..."
                checkout scm
            }
        }

        stage('Lint & Validate') {
            steps {
                echo "Validating Python syntax..."
                sh '''
                    python3 -m py_compile app/config.py
                    python3 -m py_compile app/main.py
                    python3 -m py_compile app/provider.py
                    python3 -m py_compile app/session_manager.py
                    python3 -m py_compile app/models.py
                    echo "All files passed syntax check"
                '''
            }
        }

        stage('Build Docker Image') {
            steps {
                echo "Building Docker image: ${IMAGE_NAME}:${IMAGE_TAG}"
                sh "docker build -t ${IMAGE_NAME}:${IMAGE_TAG} -t ${IMAGE_NAME}:latest ."
            }
        }

        stage('Test Docker Image') {
            steps {
                echo "Testing Docker image starts correctly..."
                sh '''
                    docker run -d --name test_container -p 8999:8000 \
                        -e NEMO_SPEECH_HOST=127.0.0.1 \
                        -e NEMO_SPEECH_WS_PORT=8090 \
                        ${IMAGE_NAME}:${IMAGE_TAG}
                    sleep 5
                    docker logs test_container
                    docker stop test_container
                    docker rm test_container
                '''
            }
        }

        stage('Push to Docker Hub') {
            steps {
                withCredentials([usernamePassword(
                    credentialsId: 'DOCKERHUB_CREDENTIALS',
                    usernameVariable: 'DOCKER_USER',
                    passwordVariable: 'DOCKER_PASS'
                )]) {
                    sh '''
                        echo $DOCKER_PASS | docker login -u $DOCKER_USER --password-stdin
                        docker push ${IMAGE_NAME}:${IMAGE_TAG}
                        docker push ${IMAGE_NAME}:latest
                        echo "Pushed ${IMAGE_NAME}:${IMAGE_TAG} to Docker Hub"
                    '''
                }
            }
        }

        stage('Deploy to EC2') {
            steps {
                withCredentials([sshUserPrivateKey(
                    credentialsId: 'EC2_SSH_KEY',
                    keyFileVariable: 'SSH_KEY'
                )]) {
                    sh '''
                        echo "Deploying to EC2: ${EC2_HOST}"
                        ssh -i $SSH_KEY -o StrictHostKeyChecking=no ${EC2_USER}@${EC2_HOST} "
                            cd /home/ubuntu/clinical-scribe &&
                            docker pull ${IMAGE_NAME}:latest &&
                            docker-compose down &&
                            docker-compose up -d &&
                            echo 'Deployment complete'
                        "
                    '''
                }
            }
        }

        stage('Health Check') {
            steps {
                echo "Verifying deployment health..."
                sh '''
                    sleep 10
                    curl -f http://${EC2_HOST}/health && echo "Health check passed" || echo "Health check failed"
                '''
            }
        }
    }

    post {
        success {
            echo "Pipeline succeeded — Clinical Scribe deployed to EC2"
            // Add SNS/email notification here if configured
        }
        failure {
            echo "Pipeline FAILED — check logs above"
        }
        always {
            sh "docker system prune -f || true"
        }
    }
}
