# Week 8 Warmup

## Part 1 — Cloud Concepts

### 1. The economics of cloud computing

Cloud computing shifts spending from an upfront capital expense for servers to an operating expense based on what I use. Owning servers means paying for enough hardware to handle peak demand and maintaining it even when it sits idle.

### 2. Vertical and horizontal scaling

Vertical scaling means upgrading one machine, such as giving a database server more RAM. Horizontal scaling means adding machines that share the work, such as running more copies of a web app behind a load balancer.

- **Viral launch:** Scale horizontally by adding app instances to serve more users at once.
- **Slow training job:** Scale vertically by moving the job to a machine with a faster GPU and more RAM.
- **File pipeline:** Scale horizontally by spreading independent files across more workers.

### 3. Service models

- **Gmail — SaaS.** Google runs the email application and I use it through my account.
- **Azure Virtual Machines — IaaS.** Azure supplies virtual hardware while I manage the guest OS and software.
- **AWS S3 — IaaS.** AWS supplies storage infrastructure, and I control which objects I store and who can access them.
- **GitHub Codespaces — PaaS.** GitHub hosts the development environment, and I configure the tools and dependencies my code needs.
- **Snowflake — SaaS.** Snowflake runs the data warehouse software while I configure access and use it to store and query data.
- **Supabase — BaaS.** Supabase handles common application backend services, including PostgreSQL, authentication, and APIs.

**IaaS** gives me building blocks such as an Azure VM. I manage the guest OS, its updates, and the applications and data I put on it.

**PaaS** gives me a managed environment for my code, such as GitHub Codespaces. I manage my code, dependencies, and development configuration.

**SaaS** gives me an application I can use immediately, such as Gmail. I manage my account settings, access, and content.

### 4. Managed data platforms

A managed platform like Snowflake supplies an integrated environment for storing and querying data. Compared with assembling the stack directly on AWS or GCP, I spend less time provisioning, maintaining, and scaling it, and I give up some ability to customize the infrastructure or move workloads elsewhere. The managed platform can also cost more than running the underlying resources directly.

### 5. When local infrastructure makes sense

If my dataset fits comfortably on one machine and the work has modest compute needs, running locally is often faster and cheaper. That makes local processing a good starting point for a prototype.

## Part 2 — Cloud Landscape

### 1. The three hyperscalers

- **Amazon Web Services (AWS)** has a broad catalog of infrastructure and managed services that suits organizations with many different workloads.
- **Microsoft Azure** integrates with Microsoft's enterprise tools and suits organizations that already use Windows, Microsoft 365, or Microsoft identity services.
- **Google Cloud Platform (GCP)** is strong in analytics and machine learning and suits data teams that want services like BigQuery and Vertex AI.

### 2. Why the course uses Supabase

1. Students can set up their own free projects without waiting for an Azure tenant invitation.
2. PostgreSQL gives students practice querying structured data with SQL, a skill that applies across data projects.
3. Keeping raw and enriched weather data in two related tables makes each stage of the pipeline easier to inspect and debug.

A useful way to choose a cloud tool is to list the project's real requirements first, then compare how quickly each option gets the team working, what it costs, and how much infrastructure the team will have to manage.

### 3. Choosing a service

- **10 TB of images:** Use object storage such as Amazon S3 and retrieve each image by its object key.
- **Four-hour GPU training job:** Use on-demand GPU compute such as Amazon EC2 P3 and terminate the instance once the job is done.
- **Web API with variable traffic:** Use serverless compute such as Google Cloud Run, which can add instances as traffic grows and scale them down as traffic falls.
- **Structured input to an LLM:** Use an LLM API such as the OpenAI Responses API to send the input and receive generated text.

### 4. A two-provider data project

I would build a pipeline that pulls daily bike-share trip files and reports how ridership changes by weekday and hour. I would keep the original CSVs in Amazon S3, run a scheduled loader on AWS Lambda, and store the daily aggregates in Supabase PostgreSQL for a dashboard.

Putting the database on AWS too could simplify billing, networking, and access management. I would give up the Supabase dashboard and its auto-generated API, which could save setup time for a small project.
