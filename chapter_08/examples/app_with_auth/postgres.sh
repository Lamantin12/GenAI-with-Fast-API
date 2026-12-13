# The chapter 7 container (7-1) for this app: its own database and data folder, on host port 5434.
# 5432 belongs to the Homebrew Postgres on this Mac and 5433 to chapter 7's container.
docker run -p 5434:5432  \
	-e POSTGRES_USER=fastapi \
	-e POSTGRES_PASSWORD=mysecretpassword \
	-e POSTGRES_DB=auth_db \
	-e PGDATA=/var/lib/postgresql/data \
  -v "$(pwd)"/dbstorage:/var/lib/postgresql/data \
  postgres:latest
